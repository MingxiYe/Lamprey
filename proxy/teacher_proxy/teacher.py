"""Teacher client: build the review prompt, call the configured teacher endpoint, and turn its reply into a
validated verdict. Every failure (timeout, HTTP error, unparsable or invalid reply) yields stuck=False with
`error` set, so the proxy releases the student's original turn (fail open). After `breaker_failures` failed
calls in a row the teacher counts as down for `breaker_pause_s`, and the proxy holds no turn meanwhile."""
from __future__ import annotations

import asyncio
import json
import os
import re
import time
from dataclasses import dataclass, field

import aiohttp

from .auth import Masker
from .config import TeacherConfig
from .markup import reflection_problem

LEVELS = ("L1", "L2", "L3", "L4")
SLOT = re.compile(r"\{(view|thinking|action)\}")
# In the "full" view the teacher is given the run as a real conversation (view.transcript_messages)
# plus this system prompt; the run status and the student's current draft go in the final user message.
_SYSTEM_PROMPT_FILE = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                                   "prompts", "teacher-system.md")


def default_system_prompt() -> str:
    return open(_SYSTEM_PROMPT_FILE).read()

DEFAULT_PROMPT = """You are reviewing an AI coding agent that works on a task in a sandbox. You do NOT have the solution; reason only from what is shown.

You see (1) a compact view of the agent's trajectory so far, and (2) the agent's CURRENT turn: its thinking and the action it is about to take.

Decide whether the agent is CONFIDENTLY STUCK, by one of these patterns:
- loop: the same command / edit / input repeated 3+ times with the same failure, and the proposed action repeats it again
- no feedback: many steps without running anything that could show progress
- unverified assumption: it builds on a belief about the environment or the task without the cheap check it could do
- missed signal: an error or result in a tool output that it did not act on
- dead axis: many steps varying something that cannot change the outcome
- wrong target: work on something other than what the task asks for
- self-reported: its own thinking says it is out of ideas or going in circles
Do NOT intervene if it is making progress, trying something genuinely new, or the proposed action is a sensible new step.

If you intervene:
- Pick the LOWEST help level that could plausibly unblock it, and reveal only what that level allows:
  L1 = only that it is stuck and on what kind of thing; L2 = where to look; L3 = a condition to satisfy or a fact to check (not the answer); L4 = the concrete next move. Never write the full answer.
- Write a short self-reflection (1-4 sentences) IN THE AGENT'S OWN VOICE: read its thinking below and match its language, style and terminology; first person; as its own realization. Never use words like "hint", "teacher", "note", "you".
- Optionally set cut_after to a short snippet (8 to 120 characters) copied EXACTLY from the CURRENT turn's thinking, at the point where it first went wrong; everything after that snippet is dropped and your reflection placed there. Use null to append at the end of its thinking.
- You may be wrong; you have no oracle. If unsure, use a lower level or do not intervene.

Output STRICT JSON only, no other text:
{"stuck": true|false, "level": "L1"|"L2"|"L3"|"L4"|null, "cut_after": "<exact snippet>"|null, "reflection": "<self-reflection in the agent's voice>"|null, "reason": "<which pattern you saw, one sentence>"}

TRAJECTORY SO FAR:
{view}

CURRENT TURN - THINKING:
{thinking}

CURRENT TURN - PROPOSED ACTION:
{action}
"""


@dataclass
class Verdict:
    stuck: bool = False
    level: str | None = None
    cut_after: str | None = None
    reflection: str | None = None
    reason: str | None = None
    error: str | None = None
    note: str | None = None
    latency_s: float = 0.0
    raw: str = field(default="", repr=False)
    prompt: str = field(default="", repr=False)
    call: dict | None = None           # what the endpoint reported: usage, stop_reason, thinking length, call seconds

    def record(self) -> dict:
        return {"stuck": self.stuck, "level": self.level, "cut_after": self.cut_after,
                "reflection": self.reflection, "reason": self.reason,
                "error": self.error, "note": self.note, "latency_s": round(self.latency_s, 2), "call": self.call,
                "raw": self.raw}


def build_prompt(template: str, view: str, thinking: str, action: str, max_chars: int = 60000) -> str:
    """Fill the three slots in ONE pass (text inside a slot value is never substituted again) and keep the
    prompt under max_chars by cutting the oldest part of the trajectory view."""
    values = {"view": view, "thinking": thinking or "(empty)", "action": action}
    fixed = len(SLOT.sub("", template)) + len(values["thinking"]) + len(values["action"])
    room = max(0, max_chars - fixed - 40)
    if len(view) > room:
        values["view"] = f"…[{len(view) - room} earlier chars cut]… " + view[len(view) - room:]
    return SLOT.sub(lambda m: values[m.group(1)], template)


def final_user_message(status: str, thinking: str, action: str) -> str:
    """The last user message of the teacher's conversation — the run status and the student's current draft
    (not executed yet). The run itself is the earlier messages, so only this short part changes each review (the
    gateway caches the shared prefix); the teacher's own earlier nudges are marked inline inside that run."""
    return ("RUN STATUS: " + (status or "(unknown)")
            + "\n\nTHE STUDENT'S CURRENT DRAFT for the next step (not executed yet). Its thinking so far:\n"
            + (thinking or "(empty)") + "\n\nThe action it is about to take:\n" + (action or "(none)")
            + "\n\nStanding here, decide, and output the JSON object only.")


def _extract_object(text: str) -> dict | None:
    """The verdict object, tolerant of a prose wrapper, a ```json fence, a stray brace or a raw newline in a string:
    scan each '{' and keep the first object that decodes and carries a verdict field."""
    dec = json.JSONDecoder(strict=False)
    i = 0
    while True:
        s = text.find("{", i)
        if s < 0:
            return None
        try:
            obj, _ = dec.raw_decode(text, s)
        except ValueError:
            i = s + 1
            continue
        if isinstance(obj, dict) and ({"intervene", "stuck", "reflection", "reason", "level"} & set(obj)):
            return obj
        i = s + 1


def _add_note(v: Verdict, note: str | None) -> None:
    if note:
        v.note = "; ".join(x for x in (v.note, note) if x)


def _as_bool(x) -> bool | None:
    """A JSON boolean, or the strings "true" / "false"; anything else is None."""
    if isinstance(x, bool):
        return x
    if isinstance(x, str) and x.strip().lower() in ("true", "false"):
        return x.strip().lower() == "true"
    return None


def parse_verdict(text: str, max_reflection_chars: int) -> Verdict:
    d = _extract_object(text)
    if d is None:
        return Verdict(error="no JSON object in reply", raw=text)
    level, cut, refl, reason = d.get("level"), d.get("cut_after"), d.get("reflection"), d.get("reason")
    # `intervene` (a JSON boolean, or the strings "true"/"false"; the older `stuck` key is read too) is the
    # sole trigger. memory / assessment / issue were dropped. If `intervene` is present but not a boolean it is an
    # error that counts toward the breaker; if it is omitted entirely, it is inferred from whether a reflection is
    # present, so a well-formed "do nothing" reply is not an error and a clear nudge is never silently dropped
    # (an off_track reflection at L2 would otherwise be lost when intervene is missing). An intervening verdict
    # still has to pass the level / reflection checks below.
    intervene = _as_bool(d.get("intervene"))
    if intervene is None:
        intervene = _as_bool(d.get("stuck"))                    # tolerate the older key name
    schema_note = schema_err = None
    if intervene is None:
        if "intervene" in d or "stuck" in d:                    # present but garbage
            trigger, schema_err = False, "intervene is not a boolean"
        else:                                                   # omitted: infer from whether a reflection was given
            trigger = bool(isinstance(refl, str) and refl.strip())
            schema_note = "intervene missing; inferred from the reflection"
    else:
        trigger = intervene
    v = Verdict(stuck=trigger, level=level if isinstance(level, str) else None,
                cut_after=cut if isinstance(cut, str) and cut else None,
                reflection=refl.strip() or None if isinstance(refl, str) else None,
                reason=str(reason)[:500] if reason is not None else None, raw=text)
    _add_note(v, schema_note)
    if schema_err:
        v.error = schema_err
    if not v.stuck:
        return v
    problems = []
    if v.level not in LEVELS:
        problems.append(f"level {level!r}")
    if refl is not None and not isinstance(refl, str):
        problems.append("reflection is not a string")
    elif not v.reflection:
        problems.append("empty reflection")
    elif len(v.reflection) > max_reflection_chars:
        problems.append(f"reflection longer than {max_reflection_chars} chars")
    else:
        bad = reflection_problem(v.reflection)
        if bad:
            problems.append(bad)
    if v.cut_after is not None and (not 8 <= len(v.cut_after) <= 120 or reflection_problem(v.cut_after)):
        _add_note(v, "cut_after ignored (length or markup); reflection appended at the end")
        v.cut_after = None
    if problems:
        v.error = "invalid verdict: " + ", ".join(problems)
        v.stuck = False
    return v


def transient(status: int, text: str) -> bool:
    """A failure worth another try right away: rate limiting, a gateway or overload status, or the gateway saying it
    has no live backend for the model. Anything else (bad request, auth, a model error) fails at once as before."""
    return status in (429, 502, 503, 504) or (status in (400, 500) and "no service available" in text)


class _Reply(str):
    """The teacher's reply text; .meta holds what the endpoint reported about the call (for the review log)."""
    meta: dict | None = None


class Teacher:
    def __init__(self, cfg: TeacherConfig, session: aiohttp.ClientSession, max_reflection_chars: int) -> None:
        self.cfg = cfg
        self.session = session
        self.max_reflection_chars = max_reflection_chars
        self.template = (open(cfg.prompt_file).read() if cfg.prompt_file
                         else default_system_prompt() if cfg.view == "full" else DEFAULT_PROMPT)
        self.sem = asyncio.Semaphore(max(1, cfg.concurrency))
        self.scrub = Masker(cfg.key)
        self.failures = 0
        self.down_until = 0.0

    def available(self) -> bool:
        return time.monotonic() >= self.down_until

    def busy(self) -> bool:
        """Every concurrency slot is taken, so a review now would wait in line (the proxy skips it instead)."""
        return self.sem.locked()

    async def _call(self, prompt: str) -> str:
        return await self._call_conv([{"role": "user", "content": prompt}], None)

    async def _call_conv(self, messages: list, system: str | None) -> str:
        """Post a conversation to the teacher endpoint. system is a top-level field for the anthropic api and a
        leading system message for the openai api."""
        c = self.cfg
        headers = {"Content-Type": "application/json", "Accept-Encoding": "identity"}
        body = {"model": c.model, "max_tokens": c.max_tokens, "messages": messages}
        if c.temperature is not None:       # some models (e.g. Claude 5.5) reject a temperature parameter
            body["temperature"] = c.temperature
        if c.api == "openai":
            url = c.url + "/v1/chat/completions"
            headers["Authorization"] = f"Bearer {c.key}"
            if system:
                body["messages"] = [{"role": "system", "content": system}] + messages
        else:
            url = c.url + "/v1/messages"
            headers.update({"x-api-key": c.key, "Authorization": f"Bearer {c.key}", "anthropic-version": "2023-06-01"})
            if system:
                body["system"] = system
        async with self.sem:
            t0 = time.monotonic()
            attempt = 0
            while True:
                attempt += 1
                async with self.session.post(url, json=body, headers=headers, allow_redirects=False,
                                             timeout=aiohttp.ClientTimeout(total=c.timeout_s)) as r:
                    text = await r.text()
                    status = r.status
                if status == 200:
                    break
                if attempt > c.retries or not transient(status, text):
                    tries = f" (after {attempt} tries)" if attempt > 1 else ""
                    raise RuntimeError(f"HTTP {status}{tries}: {text[:200]}")
                await asyncio.sleep(c.retry_backoff_s * 2 ** (attempt - 1))
            call_s = round(time.monotonic() - t0, 2)               # the call itself, without the wait for a slot
        d = json.loads(text)
        if c.api == "openai":
            choice = (d.get("choices") or [{}])[0]
            msg = choice.get("message") or {}
            content = msg.get("content")
            if isinstance(content, list):
                content = "".join(p.get("text", "") for p in content if isinstance(p, dict))
            out = _Reply(content if isinstance(content, str) else "")
            out.meta = {"call_s": call_s, "attempts": attempt, "usage": d.get("usage"), "stop_reason": choice.get("finish_reason"),
                        "served_model": d.get("model"),
                        "thinking_chars": len(msg.get("reasoning_content") or "")}
            return out
        blocks = [b for b in d.get("content") or [] if isinstance(b, dict)]
        out = _Reply("".join(b.get("text", "") for b in blocks if b.get("type") == "text"))
        # the thinking is dropped for parsing but measured: how long the teacher thinks is what decides its latency.
        # served_model is what the endpoint says it ran, which is not always the name we asked for (a gateway can route
        # a model name to a different backend); recording it keeps the logs able to tell afterwards.
        out.meta = {"call_s": call_s, "attempts": attempt, "usage": d.get("usage"), "stop_reason": d.get("stop_reason"),
                    "served_model": d.get("model"),
                    "thinking_chars": sum(len(b.get("thinking") or "") for b in blocks if b.get("type") == "thinking"),
                    "blocks": [b.get("type") for b in blocks][:10]}
        return out

    async def review(self, view: str, thinking: str, action: str, timeout: float) -> Verdict:
        prompt = build_prompt(self.template, view, thinking, action, self.cfg.max_prompt_chars)
        return await self._review(self._call(prompt), prompt, timeout)

    async def review_full(self, transcript: list, final_user: str, timeout: float) -> Verdict:
        """v2: the run is the conversation `transcript` (view.transcript_messages, masked); final_user is the last
        user message (notes, status, current draft; masked). self.template is the system prompt. The log records the
        small changing part (final_user) and the transcript's size, not the whole run every review."""
        messages = transcript + [{"role": "user", "content": [{"type": "text", "text": final_user}]}]
        chars = sum(len(b.get("text", "")) for m in transcript for b in m.get("content") or [])
        record = (f"[full view: system {len(self.template)} chars, run {len(transcript)} messages / {chars} chars]\n\n"
                  + final_user)
        return await self._review(self._call_conv(messages, self.template), record, timeout)

    async def _review(self, call, prompt_record: str, timeout: float) -> Verdict:
        t0 = time.monotonic()
        try:   # one deadline for waiting on the semaphore and for the call
            reply = await asyncio.wait_for(call, max(0.0, timeout))
            v = parse_verdict(reply, self.max_reflection_chars)
            v.call = getattr(reply, "meta", None)
        except asyncio.CancelledError:
            raise
        except Exception as ex:                       # network, HTTP, timeout, JSON shape: all fail open
            v = Verdict(error=self.scrub(f"{type(ex).__name__}: {str(ex)[:300]}"))
        v.latency_s, v.prompt = time.monotonic() - t0, prompt_record
        failed = v.error is not None and not v.error.startswith("invalid verdict")
        self.failures = self.failures + 1 if failed else 0
        if self.failures >= self.cfg.breaker_failures:
            self.down_until, self.failures = time.monotonic() + self.cfg.breaker_pause_s, 0
        return v
