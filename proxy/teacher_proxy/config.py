"""Proxy configuration: one JSON file, checked at start (unknown keys, types, ranges). Secrets (teacher key,
upstream key, trial-token secret) are read from separate files and never logged."""
from __future__ import annotations

import os
import re
import sys
from dataclasses import dataclass, field, fields

MODES = ("off", "dry", "on")
REGEN_MODES = ("continue", "close_think", "api")   # api: regenerate the whole turn via a plain /v1/messages
                                                   # gateway, injecting the reflection as transient guidance (no vLLM)
TEACHER_VIEWS = ("compact", "full")


@dataclass
class Listener:
    host: str
    port: int
    upstream: str          # model server base URL without a path, e.g. http://127.0.0.1:8000


@dataclass
class TeacherConfig:
    url: str               # base URL; "anthropic" api posts to {url}/v1/messages, "openai" to {url}/v1/chat/completions
    model: str
    key: str = field(default="", repr=False)
    api: str = "anthropic"
    timeout_s: float = 90.0
    max_tokens: int = 1500
    temperature: float = 0.3
    concurrency: int = 4
    prompt_file: str | None = None
    max_prompt_chars: int = 60000
    breaker_failures: int = 5          # this many teacher failures in a row ...
    breaker_pause_s: float = 300.0     # ... and no turn is held for this long
    # a gateway can answer 30-60% of calls at once with HTTP 400 "no service available" (a dead backend
    # behind it) and the next call usually went through. A fast, transient failure is retried this many times with
    # retry_backoff_s, 2x, 4x... between tries; all tries share the review's one deadline. 0 = the old fail-open-at-once.
    retries: int = 3
    retry_backoff_s: float = 1.0
    # what the teacher sees (the teacher keeps no notes between reviews)
    view: str = "compact"              # compact: recent turns, clipped; full: the whole run, nothing clipped
    transcript_max_chars: int = 3000000  # full view: above this the middle of the run is left out (start and end kept)


@dataclass
class AuthConfig:
    secret: bytes = field(repr=False)          # trial-token secret (auth.trial_token)
    upstream_key: str = field(repr=False)      # the model server's key, added by the proxy


@dataclass
class ProxyConfig:
    listeners: list[Listener]
    log_dir: str
    mode: str = "off"                  # off: pass-through only; dry: review + log, always release the original; on: full
    review_every: int = 10             # N: hold a main-agent turn every N main turns
    regen: str = "continue"            # continue: student keeps reasoning after the reflection; close_think: we close </think>
    keepalive_s: float = 5.0           # SSE comment interval while a turn is held (egress sidecar cuts ~15 s of silence)
    hold_deadline_s: float = 1200.0    # a held turn is released within this time (Claude Code with
                                       # CLAUDE_STREAM_IDLE_TIMEOUT_MS=1800000 gives up after about 30 min)
    review_reserve_s: float = 300.0    # time kept for teacher + regeneration; a longer generation is not reviewed
    view_max_chars: int = 24000        # budget of the compact trajectory view sent to the teacher
    max_reflection_chars: int = 1500
    record_samples: bool = False       # samples.jsonl: each main / sub-agent model call's request and the reply
                                       # actually delivered to the agent (regenerated turns carry the reflection span)
    regen_max_tokens: int | None = None  # None: use the held request's max_tokens
    body_timeout_s: float = 120.0      # reading an agent's request body
    health_path: str = "/health"       # upstream path the proxy's /health probes (a plain gateway has /v1/models, not /health)
    teacher: TeacherConfig | None = None
    auth: AuthConfig | None = None


def _read_secret(path: str, what: str) -> str:
    value = open(path).read().strip()
    if not value:
        raise ValueError(f"{what}: {path} is empty")
    return value


def _check(obj, ranges: dict[str, tuple]) -> None:
    for name, (kind, lo, hi) in ranges.items():
        v = getattr(obj, name)
        if v is None and kind is not str:
            if name in ("regen_max_tokens", "prompt_file", "temperature"):   # temperature null: do not send it (Claude 5.5)
                continue
            raise ValueError(f"{name} is missing")
        if kind is float and isinstance(v, int) and not isinstance(v, bool):
            v = float(v)
            setattr(obj, name, v)
        if not isinstance(v, kind) or isinstance(v, bool):
            raise ValueError(f"{name} must be {kind.__name__}, got {v!r}")
        if lo is not None and not lo <= v <= hi:
            raise ValueError(f"{name} must be in [{lo}, {hi}], got {v!r}")


def _known(section: str, raw: dict, allowed) -> None:
    unknown = set(raw) - set(allowed)
    if unknown:
        raise ValueError(f"{section}: unknown keys {sorted(unknown)}")


def _listener(item: dict) -> Listener:
    _known("listener", item, ("listen", "upstream"))
    m = re.fullmatch(r"(\[[0-9A-Fa-f:]+\]|[A-Za-z0-9.\-]+):(\d{1,5})", str(item.get("listen", "")))
    if not m:
        raise ValueError(f"listen must be host:port with an explicit host (0.0.0.0 is allowed), got {item.get('listen')!r}")
    host, port = m.group(1).strip("[]"), int(m.group(2))
    up = str(item.get("upstream", "")).rstrip("/")
    if not re.fullmatch(r"https?://[A-Za-z0-9.\-\[\]:]+(/[A-Za-z0-9._~\-/]*)?", up):
        raise ValueError(f"upstream must be scheme://host:port with an optional path, got {item.get('upstream')!r}")
    if not 0 < port < 65536:
        raise ValueError(f"bad port {port}")
    return Listener(host, port, up)


def load(path: str) -> ProxyConfig:
    import json
    raw = json.load(open(path))
    top = [f.name for f in fields(ProxyConfig)]
    _known("config", raw, top)
    listeners = [_listener(item) for item in raw.get("listeners") or []]
    if not listeners:
        raise ValueError("at least one listener is needed")
    teacher = None
    if raw.get("teacher") is not None:
        t = dict(raw["teacher"])
        _known("teacher", t, [f.name for f in fields(TeacherConfig) if f.name != "key"] + ["key_file"])
        key_file = t.pop("key_file", None)
        key = _read_secret(key_file, "teacher key_file") if key_file else os.environ.get("TEACHER_API_KEY", "").strip()
        if not key:
            raise ValueError("teacher key: set key_file or TEACHER_API_KEY")
        teacher = TeacherConfig(key=key, **t)
        teacher.url = teacher.url.rstrip("/")
        if not re.fullmatch(r"https?://\S+", teacher.url) or teacher.api not in ("anthropic", "openai"):
            raise ValueError("teacher: url must be http(s)://..., api must be anthropic or openai")
        _check(teacher, {"timeout_s": (float, 1, 900), "max_tokens": (int, 64, 131072), "temperature": (float, 0, 2),
                         "concurrency": (int, 1, 64), "max_prompt_chars": (int, 4000, 4000000),
                         "breaker_failures": (int, 1, 1000), "breaker_pause_s": (float, 0, 86400),
                         "retries": (int, 0, 10), "retry_backoff_s": (float, 0, 60),
                         "transcript_max_chars": (int, 10000, 4000000)})
        if teacher.view not in TEACHER_VIEWS:
            raise ValueError(f"teacher.view must be one of {TEACHER_VIEWS}")
    auth = None
    if raw.get("auth") is not None:
        a = raw["auth"]
        _known("auth", a, ("secret_file", "upstream_key_file"))
        auth = AuthConfig(secret=_read_secret(a["secret_file"], "auth secret_file").encode(),
                          upstream_key=_read_secret(a["upstream_key_file"], "auth upstream_key_file"))
    cfg = ProxyConfig(listeners=listeners, teacher=teacher, auth=auth,
                      **{k: v for k, v in raw.items() if k not in ("listeners", "teacher", "auth")})
    if cfg.mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}")
    if cfg.regen not in REGEN_MODES:
        raise ValueError(f"regen must be one of {REGEN_MODES}")
    if not isinstance(cfg.log_dir, str) or not cfg.log_dir:
        raise ValueError("log_dir is missing")
    if not isinstance(cfg.record_samples, bool):
        raise ValueError("record_samples must be true or false")
    if not isinstance(cfg.health_path, str) or not cfg.health_path.startswith("/"):
        raise ValueError("health_path must start with /")
    _check(cfg, {"review_every": (int, 1, 10000), "keepalive_s": (float, 0.5, 14), "hold_deadline_s": (float, 60, 1700),
                 "review_reserve_s": (float, 30, 1200), "view_max_chars": (int, 2000, 200000),
                 "max_reflection_chars": (int, 100, 4000), "regen_max_tokens": (int, 256, 262144),
                 "body_timeout_s": (float, 1, 600)})
    if cfg.review_reserve_s >= cfg.hold_deadline_s:
        raise ValueError("review_reserve_s must be smaller than hold_deadline_s")
    if cfg.mode != "off" and teacher is None:
        raise ValueError("mode dry/on needs a teacher section")
    return cfg
