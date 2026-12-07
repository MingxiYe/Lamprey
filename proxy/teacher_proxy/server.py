"""The proxy server. One aiohttp listener per upstream model server (bench keeps a trial on one server for its
prefix cache). Only these routes exist: POST /t/<trial>/v1/messages, POST /t/<trial>/v1/messages/count_tokens,
GET /t/<trial>/v1/models (forwarded to the same path upstream, query string kept raw) and GET /health (the
upstream's health). Everything else is 404.

Normal turns pass through byte for byte. Every `review_every` main-agent turns the response is held: the
upstream's message_start goes out at once (a regenerated turn keeps its id, model and prompt length), then SSE
comment keepalives, until the teacher has reviewed the turn and, in mode "on", a stuck turn has been regenerated
(regen.py). A hold ends within `hold_deadline_s`: a generation still running after hold_deadline_s -
review_reserve_s is not reviewed; the proxy sends what it has and pipes the rest without keepalives, exactly as a
direct connection would. If the upstream stream breaks, the agent's connection is cut too (Claude Code then
retries) instead of ending cleanly on half a turn. Sub-agent requests (header x-claude-code-agent-id), requests
without tools and non-stream requests are never held. Any teacher / regeneration failure releases the original
response. Logs are written after delivery and are masked (auth.Masker)."""
from __future__ import annotations

import asyncio
import hashlib
import hmac
import json
import os
import time
from dataclasses import dataclass, field

import aiohttp
from aiohttp import web

from . import regen, view
from .auth import Masker, request_token, trial_token
from .config import Listener, ProxyConfig
from .recorder import Recorder
from .sse import KEEPALIVE, EventSplitter, MessageAccumulator, build_events
from .teacher import Teacher, final_user_message

TRIAL = "{trial:[A-Za-z0-9._-]{1,128}}"
HOP = {"connection", "keep-alive", "proxy-authenticate", "proxy-authorization", "te", "trailers",
       "transfer-encoding", "upgrade", "host", "content-length"}
# aiohttp has already decompressed the request body; the proxy asks the upstream for identity responses
REQUEST_DROP = HOP | {"accept-encoding", "content-encoding"}
SUBAGENT_HEADER = "x-claude-code-agent-id"
UPSTREAM_ERRORS = (aiohttp.ClientError, ConnectionError)


class UpstreamBroke(Exception):
    """Raised after the upstream stream broke mid-response; aiohttp then closes the agent's connection without
    the final chunk, so the agent sees a broken stream, as with a direct connection."""


@dataclass
class TrialState:
    seen: dict = field(default_factory=dict)   # request key -> main-turn index (retries reuse their index)
    turns: int = 0
    last_review: int = 0
    # v2 full view: the whole run reconstructed across compactions, and the teacher's earlier nudges (marked inline)
    task: str = ""
    student_system: str = ""                         # the student's own system prompt (harness instructions, tools, task rules)
    student_tools: list = field(default_factory=list)  # the names of the tools the student can call
    archive: list = field(default_factory=list)     # ordered: student turns (assistant + its tool_result) and {"compacted": True}
    archived_ids: set = field(default_factory=set)   # turn keys already in the archive (dedupe across compactions)
    prev_msgs: int = 0
    prev_keys: set = field(default_factory=set)      # student turn keys in the previous main request
    interventions: list = field(default_factory=list)

    def turn_for(self, key: str) -> int:
        if key not in self.seen:
            self.turns += 1
            self.seen[key] = self.turns
        return self.seen[key]

    def ingest(self, body: dict) -> None:
        """Add this request's new student turns to the archive. A turn is keyed by its tool_use ids (or a hash of its
        text), so turns kept across a compaction are not duplicated and dropped turns stay in the archive from when
        they were first seen. A shorter request that also drops earlier student turns marks a compaction point for the
        teacher."""
        msgs = body.get("messages")
        if not isinstance(msgs, list) or not msgs:
            return
        if not self.task and isinstance(msgs[0], dict) and msgs[0].get("role") == "user":
            self.task = view.task_text(body)
        if not self.student_system and body.get("system"):
            self.student_system = view.system_text(body)      # the student's own instructions, for the teacher
        if not self.student_tools and isinstance(body.get("tools"), list):
            self.student_tools = [t["name"] for t in body["tools"] if isinstance(t, dict) and t.get("name")]
        keys = {_turn_key(m) for m in msgs if isinstance(m, dict) and m.get("role") == "assistant"}
        # A compaction drops earlier student turns from the history. A shorter request that drops none is Claude Code
        # tidying its own messages: it sends 2 messages then 1 at the start of a session, and 5 then 3 right after a
        # compaction. Counting those told the teacher 2k+1 compactions for k real ones; with this rule the count
        # matches Claude Code's own compact_boundary records.
        if self.prev_msgs and len(msgs) < self.prev_msgs and (self.prev_keys - keys):
            self.archive.append({"compacted": True})
        self.prev_msgs = len(msgs)
        self.prev_keys = keys
        for i, m in enumerate(msgs):
            if not isinstance(m, dict) or m.get("role") != "assistant":
                continue
            key = _turn_key(m)
            if key in self.archived_ids:
                continue
            self.archived_ids.add(key)
            self.archive.append(m)
            nxt = msgs[i + 1] if i + 1 < len(msgs) else None
            if isinstance(nxt, dict) and nxt.get("role") == "user":
                self.archive.append(nxt)


def _turn_key(m: dict) -> str:
    content = m.get("content")
    blocks = content if isinstance(content, list) else []
    ids = [b.get("id") for b in blocks if isinstance(b, dict) and b.get("type") == "tool_use" and b.get("id")]
    if ids:
        return "|".join(ids)
    text = json.dumps(content, sort_keys=True, ensure_ascii=False)
    return "h:" + hashlib.sha256(text.encode()).hexdigest()[:16]


def request_key(body: dict) -> str:
    """Identity of a main-agent request: history length + hash of its last message. A retry sends the same
    request and gets the same key; after a compaction the history changes, so the counter keeps growing."""
    msgs = body.get("messages")
    msgs = msgs if isinstance(msgs, list) else []
    last = json.dumps(msgs[-1] if msgs else None, sort_keys=True, ensure_ascii=False)
    return f"{len(msgs)}:{hashlib.sha256(last.encode()).hexdigest()[:16]}"


def relay_headers(headers) -> dict:
    return {k: v for k, v in headers.items() if k.lower() not in HOP}


async def _stop(task: asyncio.Task | None) -> None:
    if task is not None and not task.done():
        task.cancel()
        try:
            await task
        except (asyncio.CancelledError, Exception):
            pass


class Proxy:
    def __init__(self, cfg: ProxyConfig) -> None:
        self.cfg = cfg
        self.trials: dict[str, TrialState] = {}
        self.recorder = Recorder(cfg.log_dir, samples=cfg.record_samples)
        self.up: aiohttp.ClientSession | None = None       # agent traffic, relayed exactly as received
        self.aux: aiohttp.ClientSession | None = None      # teacher and regeneration calls
        self.teacher: Teacher | None = None
        self.provenance: dict = {}

    async def start(self) -> None:
        def session(**kw) -> aiohttp.ClientSession:
            return aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0), cookie_jar=aiohttp.DummyCookieJar(),
                                         timeout=aiohttp.ClientTimeout(total=None, connect=30), **kw)
        self.up, self.aux = session(auto_decompress=False), session()
        if self.cfg.teacher:
            self.teacher = Teacher(self.cfg.teacher, self.aux, self.cfg.max_reflection_chars)
        self.provenance = {
            "mode": self.cfg.mode, "regen_mode": self.cfg.regen, "review_every": self.cfg.review_every,
            "hold_deadline_s": self.cfg.hold_deadline_s,
            "teacher_model": self.cfg.teacher.model if self.cfg.teacher else None,
            "teacher_view": self.cfg.teacher.view if self.cfg.teacher else None,
            "prompt_sha256": hashlib.sha256(self.teacher.template.encode()).hexdigest()[:16] if self.teacher else None}

    async def stop(self) -> None:
        for s in (self.up, self.aux):
            if s:
                await s.close()
        self.recorder.close()

    def app(self, listener: Listener) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)

        async def messages(request: web.Request) -> web.StreamResponse:
            return await self.handle(request, listener, "v1/messages")

        async def count_tokens(request: web.Request) -> web.StreamResponse:
            return await self.handle(request, listener, "v1/messages/count_tokens")

        async def models(request: web.Request) -> web.StreamResponse:
            return await self.handle(request, listener, "v1/models")

        async def health(request: web.Request) -> web.Response:
            # carry the upstream key: a plain gateway's health_path (e.g. /v1/models) needs auth, an open /health ignores it
            hdrs = {}
            if self.cfg.auth is not None:
                hdrs = {"Authorization": f"Bearer {self.cfg.auth.upstream_key}", "x-api-key": self.cfg.auth.upstream_key}
            try:
                async with self.up.get(listener.upstream + self.cfg.health_path, headers=hdrs, allow_redirects=False,
                                       timeout=aiohttp.ClientTimeout(total=10)) as r:
                    return web.Response(status=r.status, body=await r.read())
            except Exception:
                return web.Response(status=502, text="upstream unreachable")

        async def other(request: web.Request) -> web.Response:      # not forwarded; logged so a run shows what was asked
            self.recorder.call(trial=None, kind="unknown-path", method=request.method, path=request.raw_path[:200],
                               status=404)
            return web.Response(status=404, text="not found")

        app.router.add_post(f"/t/{TRIAL}/v1/messages", messages)
        app.router.add_post(f"/t/{TRIAL}/v1/messages/count_tokens", count_tokens)
        app.router.add_get(f"/t/{TRIAL}/v1/models", models)
        app.router.add_get("/health", health)
        app.router.add_route("*", "/{tail:.*}", other)
        return app

    def upstream_headers(self, request: web.Request, trial: str) -> dict | None:
        """Headers for the upstream request, or None when trial tokens are on and the token is wrong."""
        out = {k: v for k, v in request.headers.items() if k.lower() not in REQUEST_DROP}
        out["Accept-Encoding"] = "identity"
        auth = self.cfg.auth
        if auth:
            token = (request_token(request.headers) or "").encode()
            if not hmac.compare_digest(token, trial_token(auth.secret, trial).encode()):
                return None
            out = {k: v for k, v in out.items() if k.lower() not in ("authorization", "x-api-key")}
            out["Authorization"] = f"Bearer {auth.upstream_key}"
            out["x-api-key"] = auth.upstream_key
        return out

    def masker(self, request: web.Request) -> Masker:
        return Masker(self.cfg.auth.upstream_key if self.cfg.auth else None,
                      self.cfg.teacher.key if self.cfg.teacher else None, request_token(request.headers))

    async def handle(self, request: web.Request, listener: Listener, path: str) -> web.StreamResponse:
        trial = request.match_info["trial"]
        headers = self.upstream_headers(request, trial)
        if headers is None:
            self.recorder.call(trial=trial, kind="rejected", path=path, status=401)
            return web.json_response({"type": "error", "error": {"type": "authentication_error",
                                                                  "message": "invalid trial token"}}, status=401)
        try:
            raw = await asyncio.wait_for(request.read(), self.cfg.body_timeout_s)
        except asyncio.TimeoutError:
            return web.Response(status=408, text="request body too slow")
        qs = request.rel_url.raw_query_string
        url = f"{listener.upstream}/{path}" + (f"?{qs}" if qs else "")
        if path != "v1/messages":
            return await self.passthrough(request, url, raw, headers, trial, "other")
        try:
            body = json.loads(raw)
        except ValueError:
            body = None
        if not isinstance(body, dict):
            return await self.passthrough(request, url, raw, headers, trial, "other")
        if SUBAGENT_HEADER in request.headers:
            return await self.passthrough(request, url, raw, headers, trial, "sub")
        if not body.get("tools"):
            return await self.passthrough(request, url, raw, headers, trial, "utility")
        state = self.trials.setdefault(trial, TrialState())
        turn = state.turn_for(request_key(body))
        if self.teacher is not None and self.cfg.teacher.view == "full":
            state.ingest(body)                    # keep the whole run for the full-view teacher, even on pass-through turns
        due = (self.cfg.mode != "off" and self.teacher is not None and body.get("stream") is True
               and turn - state.last_review >= self.cfg.review_every and self.teacher.available())
        if not due:
            return await self.passthrough(request, url, raw, headers, trial, "main", turn)
        prev, state.last_review = state.last_review, turn
        return await self.hold(request, listener, url, raw, headers, body, trial, turn, state, prev)

    def _record_sample(self, trial: str, kind: str, turn, raw: bytes, message, delivered: str, span) -> None:
        """One training sample: the request the student saw and the turn the agent received. Never raises."""
        try:
            request = json.loads(raw)
        except ValueError:
            return
        if not isinstance(message, dict):
            return
        self.recorder.sample(trial=trial, kind=kind, turn=turn, delivered=delivered, reflection_span=span,
                             request=request, response=message)

    async def passthrough(self, request: web.Request, url: str, raw: bytes, headers: dict, trial: str, kind: str,
                          turn: int | None = None) -> web.StreamResponse:
        t0 = time.monotonic()
        status, n = 0, 0
        keep = bytearray() if (self.recorder.samples is not None and kind in ("main", "sub")
                               and url.split("?")[0].endswith("/v1/messages")) else None
        try:
            async with self.up.request(request.method, url, data=raw if raw else None, headers=headers,
                                       allow_redirects=False) as up:
                status = up.status
                resp = web.StreamResponse(status=up.status, headers=relay_headers(up.headers))
                await resp.prepare(request)
                async for chunk in up.content.iter_any():
                    n += len(chunk)
                    if keep is not None:
                        keep += chunk
                    await resp.write(chunk)
                await resp.write_eof()
                if keep is not None and status == 200:
                    self._record_sample(trial, kind, turn, raw, assemble(bytes(keep)), "original", None)
                return resp
        finally:
            self.recorder.call(trial=trial, kind=kind, turn=turn, path=url.split("?")[0].split("/", 3)[-1],
                               status=status, bytes=n, latency_s=round(time.monotonic() - t0, 2))

    async def _keepalive(self, resp: web.StreamResponse, lock: asyncio.Lock) -> None:
        try:
            while True:
                await asyncio.sleep(self.cfg.keepalive_s)
                async with lock:
                    await resp.write(KEEPALIVE)
        except (ConnectionError, RuntimeError):
            return                  # the agent is gone or the response is finished; the hold notices on its own

    def _full_call(self, state: TrialState, body: dict, thinking: str, action: str, turn: int, mask):
        """Build the full-view teacher call: the run as a conversation (masked, structure kept; the teacher's own
        earlier nudges marked inline) and a final user message with the run status and the student's current draft."""
        cfg = self.cfg
        comp = sum(1 for x in state.archive if x.get("compacted"))
        status = (f"about turn {turn}"
                  + (f"; the student's context has been compacted {comp} time(s)" if comp else ""))
        transcript = view.transcript_messages(state.task or view.task_text(body), state.archive, mask,
                                              cfg.teacher.transcript_max_chars,
                                              student_system=state.student_system, student_tools=state.student_tools,
                                              interventions=state.interventions)
        final = final_user_message(status, mask(thinking), mask(action))
        return transcript, final

    async def hold(self, request: web.Request, listener: Listener, url: str, raw: bytes, headers: dict, body: dict,
                   trial: str, turn: int, state: TrialState, prev: int) -> web.StreamResponse:
        cfg, t0 = self.cfg, time.monotonic()
        deadline = t0 + cfg.hold_deadline_s
        gen_deadline = deadline - cfg.review_reserve_s
        mask = self.masker(request)
        rec: dict = {"trial": trial, "turn": turn, **self.provenance}
        delivered, teacher_called, status = "none", False, 0
        sample_msg, sample_span = None, None
        ka: asyncio.Task | None = None

        def give_back(reason: str) -> None:       # skipped before the teacher: the next main turn takes the slot
            rec["skipped"] = reason
            if state.last_review == turn:
                state.last_review = prev

        try:
            async with self.up.post(url, data=raw, headers=headers, allow_redirects=False) as up:
                status = up.status
                resp = web.StreamResponse(status=up.status, headers=relay_headers(up.headers))
                await resp.prepare(request)
                if up.status != 200 or not up.headers.get("Content-Type", "").startswith("text/event-stream"):
                    give_back(f"upstream answered {up.status} {up.headers.get('Content-Type', '')}")
                    async for chunk in up.content.iter_any():
                        await resp.write(chunk)
                    await resp.write_eof()
                    delivered = "original"
                    return resp

                # 1) collect the student's turn, keeping the agent's connection alive
                lock = asyncio.Lock()
                ka = asyncio.create_task(self._keepalive(resp, lock))
                received, sent = bytearray(), 0           # all upstream bytes / bytes already sent to the agent
                splitter, acc, parse_ok, piping = EventSplitter(), MessageAccumulator(), True, False
                while True:
                    remaining = gen_deadline - time.monotonic()
                    if remaining <= 0:
                        piping = True
                        break
                    try:
                        chunk = await asyncio.wait_for(up.content.readany(), remaining)
                    except asyncio.TimeoutError:
                        continue
                    except UPSTREAM_ERRORS as ex:
                        await _stop(ka)
                        await resp.write(bytes(received[sent:]))
                        raise UpstreamBroke(f"upstream stream broke: {type(ex).__name__}") from ex
                    if not chunk:
                        break
                    received += chunk
                    if not parse_ok:
                        continue
                    try:
                        for ev in splitter.feed(chunk):
                            if ev.data is not None:
                                acc.feed(ev.data)
                            if sent == 0 and ev.name == "message_start" and received.startswith(ev.raw):
                                async with lock:
                                    await resp.write(ev.raw)
                                sent = len(ev.raw)
                    except (ConnectionError, RuntimeError):
                        raise
                    except Exception as ex:                # a proxy bug must not cut the turn: keep relaying bytes
                        parse_ok = False
                        rec["error"] = f"parse: {type(ex).__name__}: {str(ex)[:300]}"
                rec["gen_s"] = round(time.monotonic() - t0, 2)

                if piping:                                 # 2a) too long to review: behave like a direct connection
                    give_back(f"generation still running after {cfg.hold_deadline_s - cfg.review_reserve_s:.0f} s")
                    await _stop(ka)
                    await resp.write(bytes(received[sent:]))
                    try:
                        async for chunk in up.content.iter_any():
                            if self.recorder.samples is not None:
                                received += chunk
                            await resp.write(chunk)
                    except UPSTREAM_ERRORS as ex:
                        raise UpstreamBroke(f"upstream stream broke: {type(ex).__name__}") from ex
                    await resp.write_eof()
                    delivered = "original (piped)"
                    sample_msg = assemble(bytes(received)) if self.recorder.samples is not None else None
                    return resp

                # 2b) the whole turn is here: review it
                held = acc.message() if parse_ok else None
                rec["held"] = held
                payload = None
                if held is None or acc.error or not acc.done:
                    give_back("upstream stream error, incomplete, or unparsable")
                elif deadline - time.monotonic() < min(15.0, cfg.review_reserve_s / 2):
                    give_back("no time left for the teacher")
                else:                                  # every eligible turn is reviewed, a no-tool turn included
                                                       # (reaching here means the request had tools, so the empty
                                                       # response is the student deciding to stop, not a utility call)
                    teacher_called = True
                    thinking, action = view.current_turn(held)
                    timeout = min(cfg.teacher.timeout_s, deadline - time.monotonic())
                    if cfg.teacher.view == "full":
                        transcript, final = self._full_call(state, body, thinking, action, turn, mask)
                        verdict = await self.teacher.review_full(transcript, final, timeout)
                    else:
                        verdict = await self.teacher.review(mask(view.history_view(body, cfg.view_max_chars)),
                                                            mask(thinking), mask(action), timeout)
                    rec["verdict"], rec["teacher_prompt"] = verdict.record(), verdict.prompt
                    if cfg.mode == "on" and verdict.stuck:
                        auth = {k: v for k, v in headers.items() if k.lower() in ("authorization", "x-api-key")}
                        if cfg.regen == "api":           # student on a plain gateway, no vLLM render/continue
                            result = await regen.regenerate_api(self.aux, listener.upstream, auth, body, held, verdict,
                                                                max_tokens=cfg.regen_max_tokens, deadline=deadline)
                        else:
                            result = await regen.regenerate(self.aux, listener.upstream, auth, body, held, verdict,
                                                            close_think=cfg.regen == "close_think",
                                                            max_tokens=cfg.regen_max_tokens, deadline=deadline)
                        rec["regen"] = result.record()
                        if result.ok:
                            payload = build_events(result.message, include_start=sent == 0)
                            sample_msg, sample_span = result.message, result.span
                            state.interventions.append({"turn": turn, "level": verdict.level,
                                                        "reflection": verdict.reflection})

                # 3) release one turn
                await _stop(ka)
                try:
                    await resp.write(payload if payload is not None else bytes(received[sent:]))
                    await resp.write_eof()
                except ConnectionError:
                    delivered = "none: agent disconnected during delivery"
                    return resp
                delivered = "regenerated" if payload is not None else "original"
                if payload is None:
                    sample_msg, sample_span = held, None
                return resp
        except asyncio.CancelledError:                     # the agent disconnected (handler cancellation)
            delivered = "none: agent disconnected"
            raise
        except UpstreamBroke as ex:
            rec["error"], delivered = str(ex), "partial: upstream broke"
            raise
        except Exception as ex:                            # upstream unreachable, or a proxy bug
            rec["error"] = f"{type(ex).__name__}: {str(ex)[:300]}"
            if not teacher_called:
                give_back("error before the teacher")
            raise
        finally:
            await _stop(ka)
            rec.update(delivered=delivered, total_s=round(time.monotonic() - t0, 2))
            if sample_msg is not None and delivered in ("regenerated", "original", "original (piped)"):
                self._record_sample(trial, "main", turn, raw, sample_msg, delivered, sample_span)
            self.recorder.review(**mask.deep(rec))
            self.recorder.call(trial=trial, kind="main", turn=turn, path="v1/messages", status=status,
                               reviewed=teacher_called, delivered=delivered, latency_s=rec["total_s"])

def assemble(stream: bytes) -> dict | None:
    """The final message of a /v1/messages response: SSE events accumulated, or a plain JSON body."""
    stripped = stream.lstrip()
    if stripped.startswith(b"{"):
        try:
            return json.loads(stripped)
        except ValueError:
            return None
    splitter, acc = EventSplitter(), MessageAccumulator()
    try:
        for ev in splitter.feed(stream):
            if ev.data is not None:
                acc.feed(ev.data)
    except Exception:
        return None
    return acc.message() if acc.done and not acc.error else None
