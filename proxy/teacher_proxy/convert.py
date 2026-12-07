"""Anthropic Messages request -> OpenAI chat-completions request, exactly as vLLM 0.22 builds it.

The teacher proxy re-renders the held request with vLLM's /v1/chat/completions/render, so it needs the
same chat-format request that vLLM's own /v1/messages endpoint builds internally; otherwise the
regenerated turn would be conditioned on a different prompt than the one the student saw.

Reference implementation: vllm/entrypoints/anthropic/serving.py (v0.22.0),
AnthropicServingMessages._convert_anthropic_to_openai_request and the helpers it calls
(_convert_system_message, _convert_messages, _convert_message_content, _convert_block,
_convert_tool_use_block, _convert_tool_result_block, _convert_user_tool_result, _build_base_request,
_convert_tool_choice, _convert_tools). Standard library only; this module must NOT import vLLM.
Fidelity is checked by tests/test_convert.py against vLLM's own classmethod.

Our model servers run that file with one local patch (same change as vLLM PR #52610):
a `tool_reference` item inside a tool_result becomes the text "[tool reference: NAME]" in the tool message
instead of a separate tool message whose content is a list of tool_reference objects. This module follows
the patched file, because the stock one makes the Qwen template fail (HTTP 500) on such a request.
"""
from __future__ import annotations

import copy
import json
import re
import time
from types import SimpleNamespace
from typing import Any

_INT_STRING = re.compile(r"\s*([+-]?\d[\d_]*)(?:\.0+)?\s*", re.ASCII)
_BLOCK_TYPES = (
    "text",
    "image",
    "tool_use",
    "tool_result",
    "tool_reference",
    "thinking",
    "redacted_thinking",
)
_TOOL_CHOICE_TYPES = ("auto", "any", "tool", "none")
_BOOL_TRUE = ("1", "on", "t", "true", "y", "yes")
_BOOL_FALSE = ("0", "off", "f", "false", "n", "no")


def anthropic_to_chat(body: dict) -> dict:
    """Convert an Anthropic /v1/messages request body (parsed JSON) to the OpenAI chat request vLLM uses.

    Returns a plain JSON-serialisable dict with the same `model`, `messages`, `tools`, `tool_choice` and
    sampling fields (max_tokens, temperature, top_p, top_k, stop, chat_template_kwargs, ...) that vLLM's
    conversion produces, with streaming-only fields (stream, stream_options) removed.

    Fields that vLLM's conversion sets to None are left out; `max_tokens` is also returned as
    `max_completion_tokens`, as vLLM does. Raises ValueError for a body that vLLM's request model rejects.
    `body` is not modified and the result shares no mutable object with it.
    """
    return _convert(body, tool_reference_as_text=True)


def _convert(body: dict, *, tool_reference_as_text: bool) -> dict:
    """`tool_reference_as_text=False` gives the stock v0.22.0 behaviour, used by the tests."""
    request = _parse_request(body)
    return _Converter(tool_reference_as_text).convert(request)


class _Converter:
    """Port of AnthropicServingMessages' conversion classmethods; `request` is the parsed request."""

    def __init__(self, tool_reference_as_text: bool) -> None:
        self.tool_reference_as_text = tool_reference_as_text

    def convert(self, request: SimpleNamespace) -> dict:
        openai_messages: list[dict[str, Any]] = []

        self._convert_system_message(request, openai_messages)
        self._convert_messages(request.messages, openai_messages)
        req = self._build_base_request(request, openai_messages)
        self._convert_tool_choice(request, req)
        self._convert_tools(request, req)
        return {key: value for key, value in req.items() if value is not None}

    @staticmethod
    def _convert_image_source_to_url(source: dict[str, Any]) -> str:
        source_type = source.get("type")
        if source_type == "url":
            return source.get("url", "")
        media_type = source.get("media_type", "image/jpeg")
        data = source.get("data", "")
        return f"data:{media_type};base64,{data}"

    @staticmethod
    def _convert_system_message(request: SimpleNamespace, openai_messages: list[dict[str, Any]]) -> None:
        if not request.system:
            return

        if isinstance(request.system, str):
            openai_messages.append({"role": "system", "content": request.system})
        else:
            system_prompt = ""
            for block in request.system:
                if block.type == "text" and block.text:
                    # vLLM drops Claude Code's per-request attribution block; a plain-string system is not stripped.
                    if block.text.startswith("x-anthropic-billing-header"):
                        continue
                    system_prompt += block.text
            openai_messages.append({"role": "system", "content": system_prompt})

    def _convert_messages(self, messages: list, openai_messages: list[dict[str, Any]]) -> None:
        for msg in messages:
            openai_msg: dict[str, Any] = {"role": msg.role}

            if isinstance(msg.content, str):
                openai_msg["content"] = msg.content
            else:
                self._convert_message_content(msg, openai_msg, openai_messages)

            # A user message without content (only tool_results, or empty) is dropped; an assistant one is kept.
            if not (msg.role == "user" and "content" not in openai_msg):
                openai_messages.append(openai_msg)

    def _convert_message_content(
        self,
        msg: SimpleNamespace,
        openai_msg: dict[str, Any],
        openai_messages: list[dict[str, Any]],
    ) -> None:
        content_parts: list[dict[str, Any]] = []
        tool_calls: list[dict[str, Any]] = []
        reasoning_parts: list[str] = []

        for block in msg.content:
            self._convert_block(
                block,
                msg.role,
                content_parts,
                tool_calls,
                reasoning_parts,
                openai_messages,
            )

        if reasoning_parts:
            openai_msg["reasoning"] = "".join(reasoning_parts)

        if tool_calls:
            openai_msg["tool_calls"] = tool_calls

        if content_parts:
            if len(content_parts) == 1 and content_parts[0]["type"] == "text":
                openai_msg["content"] = content_parts[0]["text"]
            else:
                openai_msg["content"] = content_parts

    def _convert_block(
        self,
        block: SimpleNamespace,
        role: str,
        content_parts: list[dict[str, Any]],
        tool_calls: list[dict[str, Any]],
        reasoning_parts: list[str],
        openai_messages: list[dict[str, Any]],
    ) -> None:
        if block.type == "text" and block.text:
            content_parts.append({"type": "text", "text": block.text})
        elif block.type == "image" and block.source:
            image_url = self._convert_image_source_to_url(block.source)
            content_parts.append({"type": "image_url", "image_url": {"url": image_url}})
        elif block.type == "thinking" and block.thinking is not None:
            reasoning_parts.append(block.thinking)
        elif block.type == "redacted_thinking":
            pass
        elif block.type == "tool_use":
            self._convert_tool_use_block(block, tool_calls)
        elif block.type == "tool_result":
            self._convert_tool_result_block(block, role, openai_messages, content_parts)
        elif block.type == "tool_reference":
            pass

    @staticmethod
    def _convert_tool_use_block(block: SimpleNamespace, tool_calls: list[dict[str, Any]]) -> None:
        tool_call = {
            "id": block.id or f"call_{int(time.time())}",
            "type": "function",
            "function": {
                "name": block.name or "",
                "arguments": json.dumps(block.input or {}),
            },
        }
        tool_calls.append(tool_call)

    def _convert_tool_result_block(
        self,
        block: SimpleNamespace,
        role: str,
        openai_messages: list[dict[str, Any]],
        content_parts: list[dict[str, Any]],
    ) -> None:
        if role == "user":
            self._convert_user_tool_result(block, openai_messages)
        else:
            tool_result_text = str(block.content) if block.content else ""
            content_parts.append({"type": "text", "text": f"Tool result: {tool_result_text}"})

    def _convert_user_tool_result(self, block: SimpleNamespace, openai_messages: list[dict[str, Any]]) -> None:
        tool_text = ""
        tool_image_urls: list[str] = []
        tool_reference: list[dict[str, Any]] = []

        if isinstance(block.content, str):
            tool_text = block.content
        elif isinstance(block.content, list):
            text_parts: list[str] = []
            for item in block.content:
                if not isinstance(item, dict):
                    continue
                item_type = item.get("type")
                if item_type == "text":
                    text_parts.append(item.get("text", ""))
                elif item_type == "image":
                    source = item.get("source", {})
                    url = self._convert_image_source_to_url(source)
                    if url:
                        tool_image_urls.append(url)
                elif item_type == "tool_reference":
                    ref_name = item.get("tool_name") or item.get("name")
                    if ref_name:
                        if self.tool_reference_as_text:
                            text_parts.append(f"[tool reference: {ref_name}]")
                        else:
                            tool_reference.append({"type": "tool_reference", "name": ref_name})
            tool_text = "\n".join(text_parts)

        # is_error is not looked at: an error result becomes an ordinary tool message.
        openai_messages.append(
            {
                "role": "tool",
                "tool_call_id": block.tool_use_id or "",
                "content": tool_text or "",
            }
        )

        if tool_image_urls:
            openai_messages.append(
                {
                    "role": "user",
                    "content": [{"type": "image_url", "image_url": {"url": img}} for img in tool_image_urls],
                }
            )

        if tool_reference:
            openai_messages.append(
                {
                    "role": "tool",
                    "tool_call_id": block.tool_use_id or "",
                    "content": tool_reference,
                }
            )

    @staticmethod
    def _build_base_request(request: SimpleNamespace, openai_messages: list[dict[str, Any]]) -> dict[str, Any]:
        return {
            "model": request.model,
            "messages": openai_messages,
            "max_tokens": request.max_tokens,
            "max_completion_tokens": request.max_tokens,
            "stop": request.stop_sequences,
            "temperature": request.temperature,
            "top_p": request.top_p,
            "top_k": request.top_k,
            "kv_transfer_params": request.kv_transfer_params,
            "chat_template_kwargs": request.chat_template_kwargs,
        }

    @staticmethod
    def _convert_tool_choice(request: SimpleNamespace, req: dict[str, Any]) -> None:
        if request.tool_choice is None:
            req["tool_choice"] = None
            return

        tool_choice_type = request.tool_choice.type
        if tool_choice_type == "auto":
            req["tool_choice"] = "auto"
        elif tool_choice_type == "any":
            req["tool_choice"] = "required"
        elif tool_choice_type == "none":
            req["tool_choice"] = "none"
        elif tool_choice_type == "tool":
            req["tool_choice"] = {"type": "function", "function": {"name": request.tool_choice.name}}

    @staticmethod
    def _convert_tools(request: SimpleNamespace, req: dict[str, Any]) -> None:
        if request.tools is None:
            return

        tools = []
        for tool in request.tools:
            function: dict[str, Any] = {"name": tool.name}
            if tool.description is not None:
                function["description"] = tool.description
            function["parameters"] = tool.input_schema
            if tool.defer_loading is not None:
                function["defer_loading"] = tool.defer_loading
            tools.append({"type": "function", "function": function})

        if req["tool_choice"] is None:
            req["tool_choice"] = "auto"
        req["tools"] = tools


# The functions below stand in for vLLM's pydantic request model (vllm/entrypoints/anthropic/protocol.py,
# AnthropicMessagesRequest): same accepted shapes and same coercions, unknown keys ignored, parsed
# objects carry every field (absent -> None).


def _fail(where: str, why: str) -> ValueError:
    return ValueError(f"invalid Anthropic request: {where}: {why}")


def _as_str(value: Any, where: str) -> str | None:
    if value is None or isinstance(value, str):
        return value
    raise _fail(where, "expected a string")


def _as_dict(value: Any, where: str) -> dict | None:
    if value is None or isinstance(value, dict):
        return value
    raise _fail(where, "expected an object")


def _as_bool(value: Any, where: str) -> bool | None:
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and value in (0, 1):
        return bool(value)
    if isinstance(value, str) and value.lower() in _BOOL_TRUE + _BOOL_FALSE:
        return value.lower() in _BOOL_TRUE
    raise _fail(where, "expected a boolean")


def _as_int(value: Any, where: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        if isinstance(value, float) and not value.is_integer():
            raise _fail(where, "expected an integer")
        return int(value)
    if isinstance(value, str):
        match = _INT_STRING.fullmatch(value)
        if match:
            try:
                return int(match.group(1))
            except ValueError:
                pass
    raise _fail(where, "expected an integer")


def _as_float(value: Any, where: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, str) and value.isascii():
        try:
            return float(value)
        except ValueError:
            pass
    raise _fail(where, "expected a number")


def _parse_block(raw: Any, where: str) -> SimpleNamespace:
    if not isinstance(raw, dict):
        raise _fail(where, "expected a content block object")
    block_type = raw.get("type")
    if not isinstance(block_type, str) or block_type not in _BLOCK_TYPES:
        raise _fail(where, f"unsupported content block type {block_type!r}")

    content = raw.get("content")
    if not (content is None or isinstance(content, str)):
        if not isinstance(content, list) or not all(isinstance(item, dict) for item in content):
            raise _fail(where, "content must be a string or a list of objects")

    _as_bool(raw.get("is_error"), f"{where}.is_error")
    return SimpleNamespace(
        type=block_type,
        text=_as_str(raw.get("text"), f"{where}.text"),
        source=_as_dict(raw.get("source"), f"{where}.source"),
        id=_as_str(raw.get("id"), f"{where}.id"),
        tool_use_id=_as_str(raw.get("tool_use_id"), f"{where}.tool_use_id"),
        name=_as_str(raw.get("name"), f"{where}.name"),
        input=_as_dict(raw.get("input"), f"{where}.input"),
        content=content,
        tool_name=_as_str(raw.get("tool_name"), f"{where}.tool_name"),
        thinking=_as_str(raw.get("thinking"), f"{where}.thinking"),
        signature=_as_str(raw.get("signature"), f"{where}.signature"),
        data=_as_str(raw.get("data"), f"{where}.data"),
    )


def _parse_blocks(raw: Any, where: str) -> list[SimpleNamespace]:
    if not isinstance(raw, list):
        raise _fail(where, "expected a list of content blocks")
    return [_parse_block(item, f"{where}[{i}]") for i, item in enumerate(raw)]


def _parse_message(raw: Any, where: str) -> SimpleNamespace:
    if not isinstance(raw, dict):
        raise _fail(where, "expected a message object")
    role = raw.get("role")
    if role not in ("user", "assistant"):
        raise _fail(f"{where}.role", "must be 'user' or 'assistant'")
    content = raw.get("content")
    if not isinstance(content, str):
        content = _parse_blocks(content, f"{where}.content")
    return SimpleNamespace(role=role, content=content)


def _parse_tool(raw: Any, where: str) -> SimpleNamespace:
    if not isinstance(raw, dict):
        raise _fail(where, "expected a tool object")
    name = raw.get("name")
    if not isinstance(name, str):
        raise _fail(f"{where}.name", "expected a string")
    input_schema = raw.get("input_schema")
    if not isinstance(input_schema, dict):
        raise _fail(f"{where}.input_schema", "expected an object")
    input_schema = copy.deepcopy(input_schema)
    if "type" not in input_schema:
        input_schema["type"] = "object"
    return SimpleNamespace(
        name=name,
        description=_as_str(raw.get("description"), f"{where}.description"),
        input_schema=input_schema,
        defer_loading=_as_bool(raw.get("defer_loading"), f"{where}.defer_loading"),
    )


def _parse_tool_choice(raw: Any) -> SimpleNamespace | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise _fail("tool_choice", "expected an object")
    choice_type = raw.get("type")
    if not isinstance(choice_type, str) or choice_type not in _TOOL_CHOICE_TYPES:
        raise _fail("tool_choice.type", f"must be one of {_TOOL_CHOICE_TYPES}")
    name = _as_str(raw.get("name"), "tool_choice.name")
    if choice_type == "tool" and not name:
        raise _fail("tool_choice.name", "required when type is 'tool'")
    return SimpleNamespace(type=choice_type, name=name)


def _parse_request(body: Any) -> SimpleNamespace:
    if not isinstance(body, dict):
        raise _fail("body", "expected an object")

    model = body.get("model")
    if not isinstance(model, str) or not model:
        raise _fail("model", "a non-empty string is required")

    raw_messages = body.get("messages")
    if not isinstance(raw_messages, list):
        raise _fail("messages", "expected a list")

    if body.get("max_tokens") is None:
        raise _fail("max_tokens", "required")
    max_tokens = _as_int(body["max_tokens"], "max_tokens")
    if max_tokens <= 0:
        raise _fail("max_tokens", "must be positive")

    _as_dict(body.get("metadata"), "metadata")
    _as_bool(body.get("stream"), "stream")

    stop_sequences = body.get("stop_sequences")
    if stop_sequences is not None:
        if not isinstance(stop_sequences, list) or not all(isinstance(s, str) for s in stop_sequences):
            raise _fail("stop_sequences", "expected a list of strings")
        stop_sequences = list(stop_sequences)

    system = body.get("system")
    if system is not None and not isinstance(system, str):
        system = _parse_blocks(system, "system")

    raw_tools = body.get("tools")
    if raw_tools is not None and not isinstance(raw_tools, list):
        raise _fail("tools", "expected a list")

    return SimpleNamespace(
        model=model,
        messages=[_parse_message(m, f"messages[{i}]") for i, m in enumerate(raw_messages)],
        max_tokens=max_tokens,
        stop_sequences=stop_sequences,
        system=system,
        temperature=_as_float(body.get("temperature"), "temperature"),
        tool_choice=_parse_tool_choice(body.get("tool_choice")),
        tools=None if raw_tools is None else [_parse_tool(t, f"tools[{i}]") for i, t in enumerate(raw_tools)],
        top_k=_as_int(body.get("top_k"), "top_k"),
        top_p=_as_float(body.get("top_p"), "top_p"),
        kv_transfer_params=copy.deepcopy(_as_dict(body.get("kv_transfer_params"), "kv_transfer_params")),
        chat_template_kwargs=copy.deepcopy(_as_dict(body.get("chat_template_kwargs"), "chat_template_kwargs")),
    )
