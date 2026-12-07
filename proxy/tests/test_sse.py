"""SSE tests. The differential ones run vLLM 0.22's own AnthropicServingMessages.message_stream_converter on a
synthetic chat-completion token stream and check that (1) our MessageAccumulator rebuilds the same message
from vLLM's events and (2) build_events emits the same sequence of events with the same fields (deltas merged:
vLLM sends one per token, build_events one per block). Synthetic content only; no GPU, model or network.
Run: cd proxy && CUDA_VISIBLE_DEVICES="" python -m unittest -v tests.test_sse
"""
from __future__ import annotations

import asyncio
import json
import os
import unittest
from types import SimpleNamespace

from teacher_proxy.sse import KEEPALIVE, EventSplitter, MessageAccumulator, build_events
from tests.stubs import turn_message, vllm_like_stream

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")
try:
    from vllm.entrypoints.anthropic.serving import AnthropicServingMessages
except ImportError as exc:                       # the non-differential tests still run
    AnthropicServingMessages = None
    _IMPORT_ERROR = exc

STOP_REASON_MAP = {"stop": "end_turn", "length": "max_tokens", "tool_calls": "tool_use"}  # serving.py __init__


def _chunk(delta: dict | None = None, finish: str | None = None, usage: dict | None = None, choices: bool = True) -> str:
    d = {"id": "chatcmpl-0123456789abcdef", "object": "chat.completion.chunk", "created": 1, "model": "qwen3.8-27b",
         "choices": [{"index": 0, "delta": delta or {}, "logprobs": None, "finish_reason": finish}] if choices else []}
    if usage:
        d["usage"] = usage
    return "data: " + json.dumps(d) + "\n\n"


def token_stream(reasoning: list[str], content: list[str], calls: list[tuple[str, list[str]]], finish: str) -> list[str]:
    u = {"prompt_tokens": 1200, "completion_tokens": 0, "total_tokens": 1200}
    out = [_chunk({"role": "assistant", "content": ""}, usage=u)]
    out += [_chunk({"reasoning": r}, usage=u) for r in reasoning]
    out += [_chunk({"content": c}, usage=u) for c in content]
    for i, (name, parts) in enumerate(calls):
        out.append(_chunk({"tool_calls": [{"index": i, "id": f"chatcmpl-tool-{i:016x}", "type": "function",
                                           "function": {"name": name, "arguments": ""}}]}, usage=u))
        out += [_chunk({"tool_calls": [{"index": i, "function": {"arguments": p}}]}, usage=u) for p in parts]
    out.append(_chunk({}, finish=finish, usage=u))
    out.append(_chunk(choices=False, usage={"prompt_tokens": 1200, "completion_tokens": 50, "total_tokens": 1250}))
    return out + ["data: [DONE]\n\n"]


async def _vllm_events(items: list[str]) -> bytes:
    async def gen():
        for it in items:
            yield it
    fake = SimpleNamespace(stop_reason_map=STOP_REASON_MAP)
    return "".join([e async for e in AnthropicServingMessages.message_stream_converter(fake, gen())]).encode()


def parse(data: bytes) -> tuple[dict, list]:
    sp, acc = EventSplitter(), MessageAccumulator()
    events = [e for e in sp.feed(data) if e.data is not None]
    for e in events:
        acc.feed(e.data)
    assert acc.done
    return acc.message(), events


def skeleton(events: list) -> list:
    """(event, index, block type or delta type, sorted keys) with consecutive same-kind deltas merged."""
    out = []
    for e in events:
        d = e.data
        if d["type"] == "content_block_delta":
            item = (e.name, d["index"], d["delta"]["type"], sorted(d["delta"]))
        elif d["type"] == "content_block_start":
            item = (e.name, d["index"], d["content_block"]["type"], sorted(d["content_block"]))
        elif d["type"] == "message_start":
            item = (e.name, None, None, sorted(d["message"]) + sorted(d["message"]["usage"]))
        elif d["type"] == "message_delta":
            item = (e.name, None, d["delta"].get("stop_reason"), sorted(d) + sorted(d["usage"]))
        else:
            item = (e.name, d.get("index"), None, sorted(d))
        if not (out and out[-1] == item and e.name == "content_block_delta"):
            out.append(item)
    return out


CASES = {
    "tool_turn": (["The build ", "failed again.", "\n"], ["\n\n"], [("Bash", ['{"command": "ls', ' /tmp"}'])], "tool_calls"),
    "text_then_two_calls": (["Two reads.\n"], ["\n\nReading both files.", "\n\n"],
                            [("Read", ['{"file_path": "/a"}']), ("Read", ['{"file_path": "/b"}'])], "tool_calls"),
    "final_answer": (["Done.\n"], ["\n\nThe crash ", "reproduces."], [], "stop"),
    "non_ascii": (["检查 ", "ünïcode\n"], ["\n\n"], [("Bash", ['{"command": "echo \\"é\\""}'])], "tool_calls"),
}


@unittest.skipIf(AnthropicServingMessages is None, "vLLM cannot be imported here")
class AgainstVllmConverter(unittest.TestCase):
    def test_accumulator_and_builder_match_vllm(self) -> None:
        for name, (reasoning, content, calls, finish) in CASES.items():
            with self.subTest(name):
                vllm_bytes = asyncio.run(_vllm_events(token_stream(reasoning, content, calls, finish)))
                msg, vllm_events = parse(vllm_bytes)
                # (1) the message our accumulator rebuilds from vLLM's events
                self.assertEqual(msg["id"], "chatcmpl-0123456789abcdef")
                self.assertEqual(msg["usage"], {"input_tokens": 1200, "output_tokens": 50})
                self.assertEqual(msg["stop_reason"], STOP_REASON_MAP[finish])
                kinds = [b["type"] for b in msg["content"]]
                self.assertEqual(kinds, ["thinking", "text"] + ["tool_use"] * len(calls))
                self.assertEqual(msg["content"][0]["thinking"], "".join(reasoning))
                self.assertRegex(msg["content"][0]["signature"], r"^[0-9a-f]{32}$")
                self.assertEqual(msg["content"][1]["text"], "".join(content))
                for b, (tool, parts) in zip(msg["content"][2:], calls):
                    self.assertEqual((b["name"], b["input"]), (tool, json.loads("".join(parts))))
                # (2) build_events: same message, same event sequence and fields
                ours = build_events(msg)
                again, our_events = parse(ours)
                self.assertEqual(again, msg)
                self.assertEqual(skeleton(our_events), skeleton(vllm_events))
                # and the same without message_start, as the proxy sends it after forwarding the upstream's
                self.assertEqual(ours.split(b"\n\n", 1)[1], build_events(msg, include_start=False))


class Splitter(unittest.TestCase):
    def test_every_chunk_boundary(self) -> None:
        data = vllm_like_stream(turn_message(), piece=5)
        whole, _ = parse(data)
        for cut in range(1, len(data)):
            sp, acc, raws = EventSplitter(), MessageAccumulator(), []
            for part in (data[:cut], data[cut:]):
                for e in sp.feed(part):
                    raws.append(e.raw)
                    if e.data is not None:
                        acc.feed(e.data)
            self.assertEqual(b"".join(raws), data)
            self.assertEqual(acc.message(), whole)

    def test_comments_crlf_and_errors(self) -> None:
        data = (KEEPALIVE + b"event: message_start\r\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"x\","
                b"\"model\":\"m\",\"usage\":{\"input_tokens\":3}}}\r\n\r\n" + b"event: error\ndata: {\"type\":\"error\","
                b"\"error\":{\"type\":\"overloaded_error\",\"message\":\"busy\"}}\n\n" + b"data: not json\n\n")
        sp, acc = EventSplitter(), MessageAccumulator()
        events = sp.feed(data)
        self.assertEqual([e.name for e in events], [None, "message_start", "error", None])
        for e in events:
            if e.data is not None:
                acc.feed(e.data)
        self.assertEqual(acc.error["type"], "overloaded_error")
        self.assertFalse(acc.done)
        self.assertEqual(acc.message()["usage"]["input_tokens"], 3)

    def test_bad_tool_json_is_kept_raw(self) -> None:
        acc = MessageAccumulator()
        for d in [{"type": "content_block_start", "index": 0, "content_block": {"type": "tool_use", "id": "t",
                                                                                "name": "Bash", "input": {}}},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta", "partial_json": '{"a": '}},
                  {"type": "content_block_stop", "index": 0}]:
            acc.feed(d)
        self.assertEqual(acc.message()["content"][0]["input_raw"], '{"a": ')


if __name__ == "__main__":
    unittest.main()
