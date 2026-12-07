"""Test doubles: a vLLM-like model server, a teacher endpoint and request builders. Synthetic content only.
No model, GPU or network beyond 127.0.0.1."""
from __future__ import annotations

import asyncio
import json
from dataclasses import dataclass, field

from aiohttp import web

TOOLS = [
    {"name": "Bash", "description": "Run a shell command.",
     "input_schema": {"type": "object", "properties": {"command": {"type": "string"}, "timeout": {"type": "number"},
                                                         "description": {"type": "string"}},
                      "required": ["command"]}},
    {"name": "Read", "description": "Read a file.",
     "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "limit": {"type": "integer"}},
                      "required": ["file_path"]}},
]

THINKING = ("The build failed again with the same linker error. I'll rebuild with the same flags and see "
            "whether it goes through this time.\n")


def turn_message(i: int = 1, tool: bool = True, thinking: str = THINKING, input_tokens: int = 1200) -> dict:
    """A student turn as vLLM's Anthropic stream describes it: [thinking, text "\\n\\n", tool_use]."""
    content = [{"type": "thinking", "thinking": thinking, "signature": "0" * 32}]
    if tool:
        content += [{"type": "text", "text": "\n\n"},
                    {"type": "tool_use", "id": f"chatcmpl-tool-{i:016x}", "name": "Bash",
                     "input": {"command": "make -j8 2>&1 | tail -5", "description": "rebuild"}}]
    else:
        content += [{"type": "text", "text": "\n\nI could not finish the task."}]
    return {"id": f"chatcmpl-{i:016x}", "model": "qwen3.8-27b", "content": content,
            "stop_reason": "tool_use" if tool else "end_turn", "usage": {"input_tokens": input_tokens, "output_tokens": 77}}


def request_body(n_turns: int, stream: bool = True, tools: bool = True, tool_choice: dict | None = None) -> dict:
    """A Claude Code-like /v1/messages request with n_turns earlier student turns in the history."""
    msgs = [{"role": "user", "content": [{"type": "text", "text": "Reproduce the bug described in /app/README."}]}]
    for i in range(n_turns):
        msgs.append({"role": "assistant", "content": [
            {"type": "thinking", "thinking": f"Step {i}: try the build.", "signature": "1" * 32},
            {"type": "text", "text": "\n\n"},
            {"type": "tool_use", "id": f"chatcmpl-tool-{i:016x}", "name": "Bash", "input": {"command": "make -j8"}}]})
        msgs.append({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": f"chatcmpl-tool-{i:016x}", "content": "ld: undefined reference", "is_error": True}]})
    body = {"model": "qwen3.8-27b", "max_tokens": 32000, "stream": stream, "temperature": 1,
            "system": [{"type": "text", "text": "x-anthropic-billing-header: cc_version=2.1.318; cc_entrypoint=cli;"},
                       {"type": "text", "text": "You are an agent in a sandbox."}],
            "messages": msgs}
    if tools:
        body["tools"] = TOOLS
    if tool_choice is not None:
        body["tool_choice"] = tool_choice
    return body


def _ev(name: str, payload: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n".encode()


def vllm_like_stream(message: dict, piece: int = 9, complete: bool = True) -> bytes:
    """Events in vLLM 0.22's shapes with many small deltas, like a real token stream."""
    u = message["usage"]
    out = [_ev("message_start", {"type": "message_start", "message": {
        "id": message["id"], "content": [], "model": message["model"], "stop_reason": None, "stop_sequence": None,
        "usage": {"input_tokens": u["input_tokens"], "output_tokens": 0}}})]
    for i, b in enumerate(message["content"]):
        t = b["type"]
        start = {"thinking": {"type": "thinking", "thinking": ""}, "text": {"type": "text", "text": ""},
                 "tool_use": {"type": "tool_use", "id": b.get("id"), "name": b.get("name"), "input": {}}}[t]
        out.append(_ev("content_block_start", {"type": "content_block_start", "index": i, "content_block": start}))
        body = {"thinking": b.get("thinking"), "text": b.get("text"),
                "tool_use": json.dumps(b.get("input"), ensure_ascii=False)}[t]
        kind, key = {"thinking": ("thinking_delta", "thinking"), "text": ("text_delta", "text"),
                     "tool_use": ("input_json_delta", "partial_json")}[t]
        for j in range(0, len(body), piece):
            out.append(_ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                   "delta": {"type": kind, key: body[j:j + piece]}}))
        if t == "thinking":
            out.append(_ev("content_block_delta", {"type": "content_block_delta", "index": i,
                                                   "delta": {"type": "signature_delta", "signature": b["signature"]}}))
        out.append(_ev("content_block_stop", {"type": "content_block_stop", "index": i}))
    out.append(_ev("message_delta", {"type": "message_delta", "delta": {"stop_reason": message["stop_reason"]},
                                     "usage": {"input_tokens": u["input_tokens"], "output_tokens": u["output_tokens"]}}))
    if complete:
        out.append(_ev("message_stop", {"type": "message_stop"}))
    return b"".join(out)


@dataclass
class Upstream:
    """vLLM-like model server. Each /v1/messages call streams `message` (or `messages[k]`, one per call)."""
    message: dict = field(default_factory=turn_message)
    messages: list | None = None
    status: int = 200
    error_body: bytes = b'{"error":{"message":"rate limited","type":"rate_limit"}}'
    complete: bool = True
    chunk: int = 37
    first_event_delay: float = 0.0
    chunk_delay: float = 0.0               # sleep between chunks (a slow generation)
    hang_after_start: float = 0.0          # sleep after the message_start event (a hung engine)
    break_after: int | None = None         # drop the connection after this many bytes
    content_type: str = "text/event-stream; charset=utf-8"
    render_len: int | None = None          # None: the held turn's input_tokens
    completion_text: str = ""
    finish_reason: str = "stop"
    requests: list = field(default_factory=list)

    def app(self) -> web.Application:
        app = web.Application(client_max_size=64 * 1024 * 1024)
        app.router.add_post("/v1/messages", self.messages_route)
        app.router.add_post("/v1/chat/completions/render", self.render_chat)
        app.router.add_post("/v1/completions/render", self.render_completion)
        app.router.add_post("/v1/completions", self.completions)
        app.router.add_get("/v1/models", self.models)
        app.router.add_post("/v1/messages/count_tokens", self.count_tokens)
        app.router.add_get("/health", self.health)
        return app

    async def count_tokens(self, request: web.Request) -> web.Response:
        await self._log(request)
        return web.json_response({"input_tokens": 1200})

    async def health(self, request: web.Request) -> web.Response:
        await self._log(request)
        return web.Response(status=200)

    async def _log(self, request: web.Request) -> bytes:
        raw = await request.read()
        try:
            parsed = json.loads(raw) if raw else None
        except ValueError:
            parsed = None
        self.requests.append({"path": request.path, "qs": request.rel_url.raw_query_string,
                              "headers": dict(request.headers), "raw": raw, "json": parsed})
        return raw

    async def messages_route(self, request: web.Request) -> web.StreamResponse:
        await self._log(request)
        if self.status != 200:
            return web.Response(status=self.status, body=self.error_body, content_type="application/json")
        msg = self.messages.pop(0) if self.messages else self.message
        data = vllm_like_stream(msg, complete=self.complete)
        resp = web.StreamResponse(status=200, headers={"Content-Type": self.content_type})
        await resp.prepare(request)
        await asyncio.sleep(self.first_event_delay)
        first_end = data.index(b"\n\n") + 2
        sent = 0
        for i in range(0, len(data), self.chunk):
            part = data[i:i + self.chunk]
            if self.break_after is not None and sent + len(part) > self.break_after:
                await resp.write(part[:self.break_after - sent])
                request.transport.abort()             # no final chunk: the client sees a broken body
                return resp
            await resp.write(part)
            sent += len(part)
            if self.hang_after_start and i < first_end <= i + self.chunk:
                await asyncio.sleep(self.hang_after_start)
            await asyncio.sleep(self.chunk_delay)
        await resp.write_eof()
        return resp

    async def render_chat(self, request: web.Request) -> web.Response:
        await self._log(request)
        n = self.render_len if self.render_len is not None else self.message["usage"]["input_tokens"]
        return web.json_response({"request_id": "r", "token_ids": list(range(1, n + 1)), "sampling_params": {}})

    async def render_completion(self, request: web.Request) -> web.Response:
        body = json.loads(await self._log(request))
        return web.json_response([{"request_id": "r", "token_ids": [100000 + ord(c) for c in body["prompt"]],
                                   "sampling_params": {}}])

    async def completions(self, request: web.Request) -> web.Response:
        await self._log(request)
        return web.json_response({"id": "cmpl-1", "object": "text_completion", "model": "qwen3.8-27b",
                                  "choices": [{"index": 0, "text": self.completion_text, "finish_reason": self.finish_reason}],
                                  "usage": {"prompt_tokens": 1, "completion_tokens": 42, "total_tokens": 43}})

    async def models(self, request: web.Request) -> web.Response:
        await self._log(request)
        return web.json_response({"object": "list", "data": [{"id": "qwen3.8-27b", "object": "model"}]})

    def paths(self) -> list[str]:
        return [r["path"] for r in self.requests]


@dataclass
class TeacherStub:
    reply: str = '{"stuck": false, "level": null, "cut_after": null, "reflection": null, "reason": "progressing"}'
    replies: list = field(default_factory=list)   # if set, returned in order (then the last repeats)
    status: int = 200
    delay: float = 0.0
    gzip: bool = False                     # compress replies even when the client asks for identity
    error_text: str = "teacher down"
    thinking: str = ""                     # if set, a thinking block goes before the text (anthropic api)
    usage: dict | None = None              # if set, returned as the reply's usage
    calls: list = field(default_factory=list)
    fail_first: int = 0                    # the first this-many calls fail with fail_status / fail_text
    fail_status: int = 400
    fail_text: str = '{"error":{"message":"no service available for rule x"}}'

    def _failure(self) -> web.Response | None:
        if len(self.calls) <= self.fail_first:
            return web.Response(status=self.fail_status, text=self.fail_text)
        if self.status != 200:
            return web.Response(status=self.status, text=self.error_text)
        return None

    def _text(self) -> str:
        if self.replies:
            return self.replies[min(len(self.calls) - 1, len(self.replies) - 1)]
        return self.reply

    def prompt(self, i: int = -1) -> str:
        """The user prompt text the teacher received on call i (compact path: one user message)."""
        return self.calls[i]["json"]["messages"][0]["content"]

    def system(self, i: int = -1) -> str:
        return self.calls[i]["json"].get("system", "")

    def convo(self, i: int = -1) -> list:
        """The messages array the teacher received on call i (full-view path)."""
        return self.calls[i]["json"]["messages"]

    def convo_text(self, i: int = -1) -> str:
        """All message text concatenated, for 'did the teacher see X' assertions."""
        out = []
        for m in self.convo(i):
            c = m.get("content")
            out.append(c if isinstance(c, str) else "".join(b.get("text", "") for b in c if isinstance(b, dict)))
        return "\n".join(out)

    def _reply(self, payload: dict) -> web.Response:
        resp = web.json_response(payload)
        if self.gzip:
            resp.enable_compression(force=web.ContentCoding.gzip)
        return resp

    def app(self) -> web.Application:
        app = web.Application()
        app.router.add_post("/v1/messages", self.anthropic)
        app.router.add_post("/v1/chat/completions", self.openai)
        return app

    async def anthropic(self, request: web.Request) -> web.Response:
        self.calls.append({"headers": dict(request.headers), "json": await request.json()})
        await asyncio.sleep(self.delay)
        if (fail := self._failure()) is not None:
            return fail
        content = ([{"type": "thinking", "thinking": self.thinking}] if self.thinking else []) + [
            {"type": "text", "text": self._text()}]
        payload = {"id": "m", "type": "message", "role": "assistant", "content": content, "stop_reason": "end_turn"}
        if self.usage is not None:
            payload["usage"] = self.usage
        return self._reply(payload)

    async def openai(self, request: web.Request) -> web.Response:
        self.calls.append({"headers": dict(request.headers), "json": await request.json()})
        await asyncio.sleep(self.delay)
        if (fail := self._failure()) is not None:
            return fail
        return self._reply({"choices": [{"message": {"role": "assistant", "content": self._text()}}]})


def stuck(reflection: str = "Hmm, the same linker error three times. The flags are not the problem; "
                            "I should look at which library defines the missing symbol.",
          level: str = "L2", cut_after: str | None = None) -> str:
    return json.dumps({"stuck": True, "level": level, "cut_after": cut_after, "reflection": reflection,
                       "reason": "loop: same build repeated"})


async def raw_status(base: str, method: str, path: str, body: bytes = b"{}") -> int:
    """Send one request with the path exactly as given (an HTTP client library would normalise it)."""
    host, port = base.split("//", 1)[1].rsplit(":", 1)
    reader, writer = await asyncio.open_connection(host, int(port))
    writer.write(f"{method} {path} HTTP/1.1\r\nHost: {host}\r\nContent-Type: application/json\r\n"
                 f"Content-Length: {len(body)}\r\nConnection: close\r\n\r\n".encode() + body)
    await writer.drain()
    line = await reader.readline()
    writer.close()
    return int(line.split()[1])


async def serve(app: web.Application) -> tuple[web.AppRunner, str]:
    runner = web.AppRunner(app, handler_cancellation=True, access_log=None)
    await runner.setup()
    site = web.TCPSite(runner, "127.0.0.1", 0)
    await site.start()
    port = site._server.sockets[0].getsockname()[1]
    return runner, f"http://127.0.0.1:{port}"
