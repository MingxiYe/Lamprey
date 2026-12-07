"""Anthropic SSE: split a byte stream into events (keeping each event's raw bytes), rebuild the message the
events describe, and serialise a message back into events in the same shape vLLM 0.22 emits
(vllm/entrypoints/anthropic/serving.py: message_stream_converter, wrap_data_with_event)."""
from __future__ import annotations

import json
import uuid
from dataclasses import dataclass


@dataclass
class Event:
    raw: bytes                 # exact bytes, including the trailing blank line
    name: str | None           # the `event:` field
    data: dict | None          # parsed `data:` JSON; None for comments / keepalives / unparsable data


class EventSplitter:
    """Incremental splitter: feed() bytes as they arrive, get back the complete events."""

    def __init__(self) -> None:
        self._buf = b""

    def feed(self, chunk: bytes) -> list[Event]:
        self._buf += chunk.replace(b"\r\n", b"\n")
        events = []
        while True:
            end = self._buf.find(b"\n\n")
            if end < 0:
                return events
            raw, self._buf = self._buf[:end + 2], self._buf[end + 2:]
            events.append(_parse(raw))

    def rest(self) -> bytes:
        return self._buf


def _parse(raw: bytes) -> Event:
    name, data_lines = None, []
    for line in raw.decode("utf-8", "replace").split("\n"):
        if line.startswith("event:"):
            name = line[6:].strip()
        elif line.startswith("data:"):
            data_lines.append(line[5:].lstrip())
    data = None
    if data_lines:
        try:
            data = json.loads("\n".join(data_lines))
        except ValueError:
            data = None
    return Event(raw, name, data if isinstance(data, dict) else None)


class MessageAccumulator:
    """Rebuild {id, model, content[], stop_reason, usage} from Anthropic stream events."""

    def __init__(self) -> None:
        self.id = ""
        self.model = ""
        self.stop_reason: str | None = None
        self.usage = {"input_tokens": 0, "output_tokens": 0}
        self.blocks: dict[int, dict] = {}
        self.error: dict | None = None
        self.done = False

    def feed(self, data: dict) -> None:
        kind = data.get("type")
        if kind == "message_start":
            m = data.get("message") or {}
            self.id, self.model = m.get("id", ""), m.get("model", "")
            self.usage.update({k: v for k, v in (m.get("usage") or {}).items() if v is not None})
        elif kind == "content_block_start":
            b = dict(data.get("content_block") or {})
            if b.get("type") == "tool_use":
                b["_json"] = ""
            self.blocks[data.get("index", len(self.blocks))] = b
        elif kind == "content_block_delta":
            b, d = self.blocks.get(data.get("index")), data.get("delta") or {}
            if b is None:
                return
            t = d.get("type")
            if t == "thinking_delta":
                b["thinking"] = b.get("thinking", "") + d.get("thinking", "")
            elif t == "signature_delta":
                b["signature"] = d.get("signature")
            elif t == "text_delta":
                b["text"] = b.get("text", "") + d.get("text", "")
            elif t == "input_json_delta":
                b["_json"] = b.get("_json", "") + d.get("partial_json", "")
        elif kind == "content_block_stop":
            b = self.blocks.get(data.get("index"))
            if b is not None and b.get("type") == "tool_use":
                raw = b.pop("_json", "")
                try:
                    b["input"] = json.loads(raw) if raw.strip() else {}
                except ValueError:
                    b["input_raw"] = raw
        elif kind == "message_delta":
            self.stop_reason = (data.get("delta") or {}).get("stop_reason", self.stop_reason)
            self.usage.update({k: v for k, v in (data.get("usage") or {}).items() if v is not None})
        elif kind == "message_stop":
            self.done = True
        elif kind == "error":
            self.error = data.get("error") or {}

    def message(self) -> dict:
        blocks = [self.blocks[i] for i in sorted(self.blocks)]
        for b in blocks:
            b.pop("_json", None)
        return {"id": self.id, "model": self.model, "content": blocks,
                "stop_reason": self.stop_reason, "usage": dict(self.usage)}


def _event(name: str, payload: dict) -> bytes:
    return f"event: {name}\ndata: {json.dumps(payload, ensure_ascii=False, separators=(',', ':'))}\n\n".encode()


def build_events(message: dict, include_start: bool = True) -> bytes:
    """Serialise a full message as one Anthropic stream, block by block, one delta per block (as the RL
    adapter does), with vLLM's event shapes and a random signature on thinking blocks. include_start=False
    leaves out message_start (the proxy has already forwarded the upstream's own)."""
    usage = message.get("usage") or {}
    out = [_event("message_start", {"type": "message_start", "message": {
        "id": message["id"], "content": [], "model": message.get("model", ""), "stop_reason": None,
        "stop_sequence": None, "usage": {"input_tokens": usage.get("input_tokens", 0), "output_tokens": 0}}})]
    if not include_start:
        out = []
    i = -1
    for b in message.get("content") or []:
        t = b.get("type")
        if t not in ("thinking", "text", "tool_use"):
            continue
        i += 1
        if t == "thinking":
            out.append(_event("content_block_start", {"type": "content_block_start", "index": i,
                                                      "content_block": {"type": "thinking", "thinking": ""}}))
            out.append(_event("content_block_delta", {"type": "content_block_delta", "index": i,
                                                      "delta": {"type": "thinking_delta", "thinking": b.get("thinking", "")}}))
            out.append(_event("content_block_delta", {"type": "content_block_delta", "index": i,
                                                      "delta": {"type": "signature_delta",
                                                                "signature": b.get("signature") or uuid.uuid4().hex}}))
        elif t == "text":
            out.append(_event("content_block_start", {"type": "content_block_start", "index": i,
                                                      "content_block": {"type": "text", "text": ""}}))
            out.append(_event("content_block_delta", {"type": "content_block_delta", "index": i,
                                                      "delta": {"type": "text_delta", "text": b.get("text", "")}}))
        elif t == "tool_use":
            out.append(_event("content_block_start", {"type": "content_block_start", "index": i, "content_block": {
                "type": "tool_use", "id": b["id"], "name": b["name"], "input": {}}}))
            out.append(_event("content_block_delta", {"type": "content_block_delta", "index": i, "delta": {
                "type": "input_json_delta",
                "partial_json": json.dumps(b.get("input") or {}, ensure_ascii=False, separators=(',', ':'))}}))
        out.append(_event("content_block_stop", {"type": "content_block_stop", "index": i}))
    out.append(_event("message_delta", {"type": "message_delta", "delta": {"stop_reason": message.get("stop_reason")},
                                        "usage": {"input_tokens": usage.get("input_tokens", 0),
                                                  "output_tokens": usage.get("output_tokens", 0)}}))
    out.append(_event("message_stop", {"type": "message_stop"}))
    return b"".join(out)


KEEPALIVE = b": keepalive\n\n"
