"""Regenerate a held turn: the student model finishes the SAME turn from its own thinking (optionally cut at
the teacher's `cut_after` snippet) followed by the teacher's reflection.

vLLM's /v1/messages can only start a new turn, so this uses the model server's lower-level routes
(vLLM 0.22): /v1/chat/completions/render (prompt token ids, ending with `<think>\\n` for Qwen3.8 thinking
mode), /v1/completions/render (prefix token ids) and /v1/completions (continuation). The continuation is
split the way vLLM's qwen3 reasoning parser splits it and its tool calls are parsed with vLLM's qwen3_xml
parser (ported in qwen_tools.py), then validated. The delivered turn has the shape vLLM's streaming path
gives a real turn: [thinking, text, tool_use...], where the text is usually just "\\n\\n" (58% of 8,536 real
turns; every real tool-call turn has the text block), with vLLM's id formats. Any failure returns ok=False
and the proxy releases the student's original turn."""
from __future__ import annotations

import asyncio
import json
import re
import time
import uuid
from dataclasses import dataclass, field

import aiohttp

from . import convert, qwen_tools
from .markup import has_control_chars, has_markup
from .teacher import Verdict
from .view import THINKING_WINDOW

END, CALL = "</think>", "<tool_call>"
CALL_BLOCK = re.compile(r"<tool_call>.*?</tool_call>", re.S)


def vllm_random_uuid() -> str:
    """vllm.utils.random_uuid: 16 hex chars. Tool-call ids are f"chatcmpl-tool-{random_uuid()}"."""
    return f"{uuid.uuid4().int & ((1 << 64) - 1):016x}"


@dataclass
class RegenResult:
    ok: bool
    message: dict | None = None
    reason: str | None = None
    cut_applied: bool = False
    span: tuple[int, int] | None = None    # code-point offsets of the reflection in the delivered thinking
    prompt_tokens: int = 0
    prefix_tokens: int = 0
    raw_text: str = ""
    finish_reason: str | None = None
    completion_tokens: int = 0
    implicit_close: bool = False           # no </think> before the tool calls; delivered as if "\n</think>\n\n" stood there
    timings: dict = field(default_factory=dict)

    def record(self) -> dict:
        return {"ok": self.ok, "reason": self.reason, "cut_applied": self.cut_applied, "span": self.span,
                "prompt_tokens": self.prompt_tokens, "prefix_tokens": self.prefix_tokens, "raw_text": self.raw_text,
                "finish_reason": self.finish_reason, "completion_tokens": self.completion_tokens,
                "implicit_close": self.implicit_close, "timings": self.timings, "message": self.message}


def thinking_of(message: dict) -> str:
    return "".join(b.get("thinking", "") for b in message.get("content") or [] if b.get("type") == "thinking")


def build_prefix(thinking: str, verdict: Verdict, close_think: bool,
                 window: int = THINKING_WINDOW) -> tuple[str, str, bool, tuple[int, int]]:
    """Return (prefix sent to the model, thinking text kept in the delivered turn up to and including the
    reflection, cut applied, reflection span in that text). The cut is at the LAST occurrence of the snippet
    inside the part of the thinking the teacher saw; a snippet found only before that part is not used."""
    kept, cut = thinking, False
    if verdict.cut_after:
        i = thinking.rfind(verdict.cut_after, max(0, len(thinking) - window))
        if i >= 0:
            kept, cut = thinking[:i + len(verdict.cut_after)], True
    kept = kept.rstrip()
    lead = kept + "\n\n" if kept else ""
    reflection = (verdict.reflection or "").strip()
    body = lead + reflection
    span = (len(lead), len(lead) + len(reflection))
    return body + ("\n</think>\n\n" if close_think else "\n\n"), body, cut, span


def split_continuation(text: str) -> tuple[str | None, str | None, bool]:
    """(reasoning tail, content, closed) for a continuation that starts inside an open <think>, mirroring
    vLLM's Qwen3ReasoningParser.extract_reasoning: split at </think>; else an implicit end at <tool_call>;
    else the output was truncated and is all reasoning."""
    if END in text:
        reasoning, _, content = text.partition(END)
        return reasoning, content or None, True
    i = text.find(CALL)
    if i != -1:
        return text[:i] or None, text[i:] or None, True
    return text, None, False


def check_content(content: str) -> str | None:
    """`content` follows </think>. Allowed: optional text, then complete tool-call blocks separated only by
    whitespace. vLLM's stream puts text between or after calls into a different block than a whole-text parse
    does, and an unfinished last call would be closed by the parser, so both are refused."""
    i = content.find(CALL)
    if i < 0:
        return None
    rest = content[i:]
    if CALL_BLOCK.sub("", rest).strip():
        return "text between or after the tool calls, or an unfinished tool call"
    if has_control_chars(rest):
        return "control characters in a tool call"
    return None


def check_calls(calls: list[dict], tools: list[dict]) -> str | None:
    """None if every call names a known tool and has a JSON object with the schema's required keys."""
    schemas = {(t.get("function") or {}).get("name"): (t.get("function") or {}).get("parameters") or {} for t in tools}
    for c in calls:
        name, args = c.get("name"), c.get("arguments")
        if name not in schemas:
            return f"unknown tool {name!r}"
        if not args:
            return f"{name} call has no arguments (cut off after <function=...>)"
        try:
            obj = json.loads(args)
        except ValueError:
            return f"arguments of {name} are not JSON"
        if not isinstance(obj, dict):
            return f"arguments of {name} are not an object"
        missing = [k for k in schemas[name].get("required") or [] if k not in obj]
        if missing:
            return f"{name} call misses required {missing}"
    return None


async def _post(session: aiohttp.ClientSession, url: str, body: dict, headers: dict, timeout: float):
    if timeout <= 1:
        raise TimeoutError("no time left before the hold deadline")
    async with session.post(url, json=body, headers=headers, allow_redirects=False,
                            timeout=aiohttp.ClientTimeout(total=timeout)) as r:
        text = await r.text()
        if r.status != 200:
            raise RuntimeError(f"{url.rsplit('/', 2)[-2:]} HTTP {r.status}: {text[:300]}")
        return json.loads(text)


async def regenerate_api(session: aiohttp.ClientSession, upstream: str, auth_headers: dict, body: dict, held: dict,
                         verdict: Verdict, max_tokens: int | None = None, deadline: float | None = None) -> RegenResult:
    """The student is served by a plain Anthropic API (a gateway), which has no vLLM render/continue
    routes, so the reflection cannot be spliced into the thinking. Instead the whole current turn is regenerated:
    the student's conversation is re-sent to /v1/messages with one transient guidance user-message carrying the
    teacher's reflection (NOT persisted in the student's own conversation — only this regeneration call sees it),
    and the fresh turn the model returns is delivered as the student's turn. The held turn's id is kept so the
    student (Claude Code) sees one consistent message id. Feasibility-check mechanism, not an in-distribution
    rollout: the guidance is explicit to the model rather than disguised as the student's own next thought."""
    t0 = time.monotonic()
    deadline = deadline if deadline is not None else t0 + 900.0
    res = RegenResult(ok=False)
    try:
        reflection = (verdict.reflection or "").strip()
        if not reflection:
            res.reason = "no reflection to inject"
            return res
        model = body.get("model")
        guidance = ("Stop before your next step and reconsider. Take this guidance into account and then continue "
                    "with your very next action: " + reflection)
        messages = list(body.get("messages") or []) + [{"role": "user", "content": guidance}]
        req = {"model": model, "max_tokens": int(max_tokens or body.get("max_tokens") or 32768), "messages": messages}
        if body.get("system") is not None:
            req["system"] = body["system"]
        if body.get("tools"):
            req["tools"] = body["tools"]
        headers = {**auth_headers, "Content-Type": "application/json", "Accept-Encoding": "identity",
                   "anthropic-version": "2023-06-01"}
        t1 = time.monotonic()
        msg = await _post(session, upstream + "/v1/messages", req, headers, min(900.0, deadline - time.monotonic()))
        res.timings["completion_s"] = round(time.monotonic() - t1, 2)
        content = msg.get("content")
        if not isinstance(content, list) or not content:
            res.reason = "regenerated turn has no content"
            return res
        if any(b.get("type") == "tool_use" for b in held.get("content") or []) \
                and not any(isinstance(b, dict) and b.get("type") == "tool_use" for b in content):
            res.reason = "held turn had a tool call, regenerated turn has none"
            return res
        res.message = {"id": held.get("id") or msg.get("id") or f"chatcmpl-{vllm_random_uuid()}",
                       "model": held.get("model") or msg.get("model") or model, "content": content,
                       "stop_reason": msg.get("stop_reason") or "end_turn", "usage": msg.get("usage") or {}}
        res.finish_reason = msg.get("stop_reason")
        res.completion_tokens = (msg.get("usage") or {}).get("output_tokens", 0)
        res.ok = True
        return res
    except Exception as ex:
        res.reason = f"{type(ex).__name__}: {str(ex)[:300]}"
        return res
    finally:
        res.timings["total_s"] = round(time.monotonic() - t0, 2)


async def regenerate(session: aiohttp.ClientSession, upstream: str, auth_headers: dict, body: dict, held: dict,
                     verdict: Verdict, close_think: bool = False, max_tokens: int | None = None,
                     deadline: float | None = None) -> RegenResult:
    """`deadline` (time.monotonic) bounds every call; default 900 s from now."""
    t0 = time.monotonic()
    deadline = deadline if deadline is not None else t0 + 900.0
    left = lambda cap: min(cap, deadline - time.monotonic())        # noqa: E731
    res = RegenResult(ok=False)
    try:
        chat = convert.anthropic_to_chat(body)
        if chat.get("tool_choice", "auto") != "auto":
            # vLLM constrains decoding for required / named tool choice; a raw completion would not
            res.reason = f"tool_choice {chat.get('tool_choice')!r} not supported"
            return res
        model = chat.get("model") or body.get("model")
        prefix, kept_body, res.cut_applied, span = build_prefix(thinking_of(held), verdict, close_think)
        if has_markup(kept_body):
            res.reason = "the kept thinking contains template / tool-call markup"
            return res
        headers = {**auth_headers, "Content-Type": "application/json", "Accept-Encoding": "identity"}

        render_req = {**chat, "add_generation_prompt": True, "continue_final_message": False}
        prompt_ids = (await _post(session, upstream + "/v1/chat/completions/render", render_req, headers, left(120)))["token_ids"]
        res.prompt_tokens = len(prompt_ids)
        # vLLM reports the original prompt length in usage (include_usage is forced on Anthropic streams):
        # a different length means our render is not the prompt the student saw
        seen = (held.get("usage") or {}).get("input_tokens") or 0
        if seen and seen != len(prompt_ids):
            res.reason = f"rendered prompt has {len(prompt_ids)} tokens, the student's had {seen}"
            return res
        prefix_ids = (await _post(session, upstream + "/v1/completions/render",
                                  {"model": model, "prompt": prefix, "add_special_tokens": False}, headers, left(120)))[0]["token_ids"]
        res.prefix_tokens = len(prefix_ids)
        res.timings["render_s"] = round(time.monotonic() - t0, 2)

        budget = max_tokens or chat.get("max_tokens") or 32768
        comp_req = {"model": model, "prompt": list(prompt_ids) + list(prefix_ids), "stream": False,
                    "max_tokens": max(256, int(budget) - len(prefix_ids))}
        for k in ("temperature", "top_p", "top_k", "stop"):
            if chat.get(k) is not None:
                comp_req[k] = chat[k]
        t1 = time.monotonic()
        comp = await _post(session, upstream + "/v1/completions", comp_req, headers, left(900))
        res.timings["completion_s"] = round(time.monotonic() - t1, 2)
        choice = (comp.get("choices") or [{}])[0]
        res.raw_text = text = choice.get("text") or ""
        res.finish_reason = choice.get("finish_reason")
        res.completion_tokens = (comp.get("usage") or {}).get("completion_tokens", 0)

        if res.finish_reason == "length":
            res.reason = "continuation hit max_tokens"
            return res
        if close_think:
            # the prefix already holds "\n</think>\n\n": vLLM's reasoning would be body + "\n", its content
            # "\n\n" + the continuation
            if END in text:
                res.reason = "a second </think> in the continuation"
                return res
            tail, content = None, "\n\n" + text
        else:
            tail, content, closed = split_continuation(text)
            if not closed:
                res.reason = "thinking not closed with </think>"
                return res
            # no </think> but a tool call: the reasoning ends at the first <tool_call>. Delivered only if the
            # checks below pass (complete, parsable, valid calls and nothing after them)
            res.implicit_close = END not in text
        if tail and has_markup(tail):
            res.reason = "tool call or template markup inside the thinking"
            return res
        content = content or ""
        problem = check_content(content)
        if problem:
            res.reason = problem
            return res

        tools = chat.get("tools") or []
        calls, _ = await asyncio.to_thread(qwen_tools.extract_tool_calls, content, tools or None)
        if res.implicit_close and not calls:
            res.reason = "no </think> and no tool call could be parsed"
            return res
        if any(b.get("type") == "tool_use" for b in held.get("content") or []) and not calls:
            res.reason = "held turn had a tool call, regenerated turn has none"
            return res
        # the text block is the text before the first call, as vLLM's streaming path emits it
        text_part = content[:content.find(CALL)] if calls else content
        if has_markup(text_part):
            res.reason = "template markup in the text before the tool call"
            return res
        problem = check_calls(calls, tools)
        if problem:
            res.reason = problem
            return res

        thinking = kept_body + "\n" if close_think else kept_body + "\n\n" + (tail or "")
        if res.implicit_close:           # the shape of a real turn: thinking ends with one "\n", text "\n\n"
            thinking, text_part = thinking.rstrip() + "\n", "\n\n"
        blocks = [{"type": "thinking", "thinking": thinking, "signature": uuid.uuid4().hex}]
        if text_part:                    # whitespace-only "\n\n" included: vLLM's streaming path emits it too
            blocks.append({"type": "text", "text": text_part})
        for c in calls:
            blocks.append({"type": "tool_use", "id": f"chatcmpl-tool-{vllm_random_uuid()}", "name": c["name"],
                           "input": json.loads(c["arguments"])})
        held_usage = held.get("usage") or {}
        res.message = {"id": held.get("id") or f"chatcmpl-{vllm_random_uuid()}", "model": held.get("model") or model,
                       "content": blocks, "stop_reason": "tool_use" if calls else "end_turn",
                       "usage": {"input_tokens": held_usage.get("input_tokens", 0),
                                 "output_tokens": len(prefix_ids) + res.completion_tokens}}
        res.span, res.ok = span, True
        return res
    except Exception as ex:
        res.reason = f"{type(ex).__name__}: {str(ex)[:300]}"
        return res
    finally:
        res.timings["total_s"] = round(time.monotonic() - t0, 2)
