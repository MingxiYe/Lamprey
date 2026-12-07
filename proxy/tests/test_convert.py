"""Differential tests: teacher_proxy.convert.anthropic_to_chat against vLLM 0.22's own Anthropic -> chat conversion.

For each request body the tests run vLLM's AnthropicServingMessages._convert_anthropic_to_openai_request on two
builds of serving.py: the stock v0.22.0 file, and the same file with the tool_reference patch our model servers
carry (a one-line patch to vLLM's Anthropic serving code), applied in memory. They compare the result of
anthropic_to_chat with each build in three ways:

1. the request dict: vLLM's ChatCompletionRequest.model_dump(exclude_unset=True) without the stream fields and
   without None values;
2. the messages exactly as vLLM builds them before pydantic validates them, key order included;
3. the rendered prompt: the Qwen3.8 chat template applied the way vLLM's renderer does it (vLLM's own
   parse_chat_messages and safe_apply_chat_template, with a tokenizer stub), once for vLLM's internal request and
   once for our dict after a JSON round trip and ChatCompletionRequest validation, as /v1/chat/completions/render
   receives it.

No GPU, model weights, network or tokenizer files are used; only the chat template file is read.

Run: cd proxy && CUDA_VISIBLE_DEVICES="" python -m unittest -v tests.test_convert
"""
from __future__ import annotations

import copy
import hashlib
import json
import logging
import os
import random
import sys
import types
import unittest
import warnings
from pathlib import Path
from typing import Any
from unittest import mock

os.environ.setdefault("CUDA_VISIBLE_DEVICES", "")

try:
    import vllm.entrypoints.anthropic.serving as stock_serving
    from tokenizers import Tokenizer, models
    from transformers import PreTrainedTokenizerFast
    from vllm.entrypoints import chat_utils
    from vllm.entrypoints.anthropic.protocol import AnthropicMessagesRequest
    from vllm.entrypoints.chat_utils import parse_chat_messages
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.renderers.hf import _detect_content_format, safe_apply_chat_template
except ImportError as exc:
    raise unittest.SkipTest(f"vLLM, transformers or tokenizers cannot be imported here: {exc}")

from teacher_proxy.convert import _convert, anthropic_to_chat

# The stock build's tool_reference request is expected to fail in the template; vLLM logs each such failure.
for _logger in ("vllm.renderers.hf", "vllm.entrypoints.chat_utils"):
    logging.getLogger(_logger).setLevel(logging.CRITICAL)

# sha256 of vllm/entrypoints/anthropic/serving.py as released (v0.22.0) and with the tool_reference patch applied;
# both values and the replacement text are copied from the patch script named above.
STOCK_SHA256 = "c7744bf7c598c8ff908204d121b04b2e98fc7506630129b6beae74cff4ff3b0b"
PATCHED_SHA256 = "85a27242a4841380bde255afc37c87b89762d00400bfebf1cc09e5f81100acdd"
PATCH_OLD = '''                    if ref_name:
                        tool_reference.append(
                            {"type": "tool_reference", "name": ref_name}
                        )
'''
PATCH_NEW = '''                    if ref_name:
                        # local patch, same change as vLLM PR #52610: keep the reference as
                        # text in the tool message; Qwen's chat template rejects non-text tool content.
                        text_parts.append(f"[tool reference: {ref_name}]")
'''

TEMPLATE_PATH = Path(
    os.environ.get(
        "QWEN_CHAT_TEMPLATE",
        "chat_template.jinja",  # set QWEN_CHAT_TEMPLATE to the student model's chat template; tests skip without it
    )
)
TEMPLATE = TEMPLATE_PATH.read_text(encoding="utf-8") if TEMPLATE_PATH.is_file() else None
FIXED_TIME = 1_700_000_000.9  # a tool_use block without an id gets f"call_{int(time.time())}"


def _build_serving_modules() -> tuple[Any, Any, str, str]:
    path = Path(stock_serving.__file__)
    stock_source = path.read_bytes().decode("utf-8")
    assert stock_source.count(PATCH_OLD) == 1, "patch anchor not found exactly once"
    patched_source = stock_source.replace(PATCH_OLD, PATCH_NEW)
    patched = types.ModuleType("vllm_anthropic_serving_with_tool_reference_patch")
    patched.__file__ = str(path)
    exec(compile(patched_source, f"{path} (tool_reference patch applied in memory)", "exec"), patched.__dict__)
    return stock_serving, patched, stock_source, patched_source


STOCK, PATCHED, STOCK_SOURCE, PATCHED_SOURCE = _build_serving_modules()
# (name, vLLM module, tool_reference_as_text)
REFERENCES = (("stock v0.22.0", STOCK, False), ("deployed (tool_reference patch)", PATCHED, True))


def run_reference(module: Any, body: dict) -> tuple[ChatCompletionRequest, dict]:
    """vLLM's own conversion of `body`: the ChatCompletionRequest and the kwargs it was constructed with."""
    captured: list[dict] = []

    def recording_ctor(**kwargs: Any) -> ChatCompletionRequest:
        captured.append(copy.deepcopy(kwargs))
        return ChatCompletionRequest(**kwargs)

    request = AnthropicMessagesRequest.model_validate(copy.deepcopy(body))
    with mock.patch.object(module, "ChatCompletionRequest", recording_ctor):
        chat = module.AnthropicServingMessages._convert_anthropic_to_openai_request(request)
    return chat, captured[0]


def expected_dict(chat: ChatCompletionRequest) -> dict:
    data = chat.model_dump(exclude_unset=True)
    for key in ("stream", "stream_options"):
        data.pop(key, None)
    data = {key: value for key, value in data.items() if value is not None}
    for tool in data.get("tools", []):
        if tool["function"].get("description") is None:
            tool["function"].pop("description", None)
    return data


def canon(value: Any) -> str:
    return json.dumps(value, sort_keys=True, ensure_ascii=False)


# ---- prompt rendering: what /v1/chat/completions/render hands to the chat template ----


class _StubModelConfig:
    enable_prompt_embeds = False
    multimodal_config = None
    trust_remote_code = False


class _StubParser:
    def __init__(self, tracker: _StubTracker) -> None:
        self.tracker = tracker

    @property
    def model_config(self) -> _StubModelConfig:
        return self.tracker.model_config

    def mm_placeholder_storage(self) -> dict:
        return {}

    def parse_image(self, image_url: str | None, uuid: str | None = None) -> None:
        self.tracker.images.append(image_url)


class _StubTracker:
    """Stands in for vLLM's multimodal item tracker: records image URLs instead of fetching them."""

    def __init__(self, model_config: _StubModelConfig, media_io_kwargs: dict | None = None) -> None:
        self.model_config = model_config
        self.images: list[str | None] = []

    def create_parser(self, mm_processor_kwargs: dict | None = None) -> _StubParser:
        return _StubParser(self)

    def resolve_items(self) -> tuple[None, None]:
        return None, None


if TEMPLATE is not None:
    # Only the template is used by apply_chat_template; the vocabulary is irrelevant.
    TOKENIZER = PreTrainedTokenizerFast(tokenizer_object=Tokenizer(models.WordLevel({"[UNK]": 0}, unk_token="[UNK]")))
    TOKENIZER.chat_template = TEMPLATE
    CONTENT_FORMAT = _detect_content_format(TEMPLATE, default="string")


def render(request: ChatCompletionRequest) -> tuple:
    """("ok", prompt text, image urls) or ("error", message), following OpenAIServingRender.render_chat."""
    trackers: list[_StubTracker] = []

    def make_tracker(model_config: _StubModelConfig, media_io_kwargs: dict | None = None) -> _StubTracker:
        trackers.append(_StubTracker(model_config, media_io_kwargs))
        return trackers[-1]

    try:
        tool_dicts = None if request.tools is None else [tool.model_dump() for tool in request.tools]
        params = request.build_chat_params(TEMPLATE, "auto").with_defaults(dict(tools=tool_dicts, tokenize=False))
        with mock.patch.object(chat_utils, "MultiModalItemTracker", make_tracker):
            conversation, _, _ = parse_chat_messages(request.messages, _StubModelConfig(), content_format=CONTENT_FORMAT)
        prompt = safe_apply_chat_template(
            _StubModelConfig(), TOKENIZER, conversation, **params.get_apply_chat_template_kwargs()
        )
        return ("ok", prompt, trackers[0].images)
    except Exception as exc:
        return ("error", f"{type(exc).__name__}: {exc}")


def revalidate(ours: dict) -> ChatCompletionRequest:
    """Our dict as the render endpoint receives it: JSON on the wire, then pydantic validation."""
    return ChatCompletionRequest.model_validate(json.loads(json.dumps(ours)))


def render_ours(ours: dict) -> tuple:
    try:
        return render(revalidate(ours))
    except Exception as exc:
        return ("error", f"not accepted by ChatCompletionRequest: {type(exc).__name__}")


STATS = {"bodies": 0, "dict comparisons": 0, "prompt comparisons": 0, "accept/reject cases": 0}


def tearDownModule() -> None:
    print(f"\ndifferential checks run: {STATS}", file=sys.stderr)


def mutable_ids(value: Any) -> set[int]:
    found: set[int] = set()
    if isinstance(value, (dict, list)):
        found.add(id(value))
        for item in value.values() if isinstance(value, dict) else value:
            found |= mutable_ids(item)
    return found


# ---- request builders ----


EPHEMERAL = {"type": "ephemeral"}
BILLING = "x-anthropic-billing-header: cc_version=2.1.318.4f2; cc_entrypoint=cli; cch=a1b2c;"


def text(value: str, **extra: Any) -> dict:
    return {"type": "text", "text": value, **extra}


def thinking(value: str, signature: str = "EuYBCkYIARgCKkDsig==") -> dict:
    return {"type": "thinking", "thinking": value, "signature": signature}


def tool_use(tool_id: str, name: str, tool_input: Any) -> dict:
    return {"type": "tool_use", "id": tool_id, "name": name, "input": tool_input}


def tool_result(tool_id: str, content: Any = None, **extra: Any) -> dict:
    block: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_id}
    if content is not None:
        block["content"] = content
    return {**block, **extra}


def png(data: str = "iVBORw0KGgoAAAANSUhEUg==") -> dict:
    return {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": data}}


def user(*blocks: dict) -> dict:
    return {"role": "user", "content": list(blocks)}


def assistant(*blocks: dict) -> dict:
    return {"role": "assistant", "content": list(blocks)}


def schema(properties: dict, required: list[str] | None = None, **extra: Any) -> dict:
    result: dict[str, Any] = {"type": "object", "properties": properties}
    if required:
        result["required"] = required
    result["additionalProperties"] = False
    result["$schema"] = "http://json-schema.org/draft-07/schema#"
    return {**result, **extra}


CC_TOOLS = [
    {
        "name": "Bash",
        "description": (
            "Executes a given bash command in a persistent shell session.\n\nBefore executing the command:\n"
            "1. Directory Verification: use `ls` to check the parent directory.\n"
            "2. Quote paths that contain spaces, e.g. cd “my dir” → ok.\n\nUsage notes:\n"
            "  - The command argument is required; stdout & stderr are returned as <output> text.\n"
        ),
        "input_schema": schema(
            {
                "command": {"type": "string", "description": "The command to execute"},
                "timeout": {"type": "number", "description": "Optional timeout in milliseconds (max 600000)"},
                "description": {"type": "string", "description": "Clear, concise description of what this command does"},
                "run_in_background": {"type": "boolean", "description": "Run in the background", "default": False},
            },
            ["command"],
        ),
    },
    {
        "name": "Read",
        "description": "Reads a file from the local filesystem. Results use `cat -n` format, starting at line 1.",
        "input_schema": schema(
            {
                "file_path": {"type": "string", "description": "The absolute path to the file to read"},
                "offset": {"type": "number", "description": "The line number to start reading from"},
                "limit": {"type": "number", "description": "The number of lines to read"},
            },
            ["file_path"],
        ),
    },
    {
        "name": "Edit",
        "description": "Performs exact string replacements in files.",
        "input_schema": schema(
            {
                "file_path": {"type": "string"},
                "old_string": {"type": "string"},
                "new_string": {"type": "string"},
                "replace_all": {"type": "boolean", "default": False},
            },
            ["file_path", "old_string", "new_string"],
        ),
    },
    {
        "name": "Grep",
        "description": "A powerful search tool built on ripgrep.",
        "input_schema": schema(
            {
                "pattern": {"type": "string"},
                "path": {"type": "string"},
                "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]},
                "-i": {"type": "boolean"},
                "-n": {"type": "boolean"},
                "head_limit": {"type": "number"},
            },
            ["pattern"],
        ),
    },
    {
        "name": "TodoWrite",
        "description": "Create and manage a structured task list.",
        "input_schema": schema(
            {
                "todos": {
                    "type": "array",
                    "items": {
                        "type": "object",
                        "properties": {
                            "content": {"type": "string", "minLength": 1},
                            "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]},
                            "activeForm": {"type": "string", "minLength": 1},
                        },
                        "required": ["content", "status", "activeForm"],
                        "additionalProperties": False,
                    },
                }
            },
            ["todos"],
        ),
    },
    {
        "name": "ToolSearch",
        "description": "Search for deferred tools by keyword.",
        "input_schema": schema({"query": {"type": "string"}, "max_results": {"type": "number", "default": 5}}, ["query"]),
        "defer_loading": False,
    },
    {
        "name": "Task",
        "description": "Launch a new agent to handle complex, multi-step tasks autonomously.",
        "input_schema": schema(
            {"description": {"type": "string"}, "prompt": {"type": "string"}, "subagent_type": {"type": "string"}},
            ["description", "prompt", "subagent_type"],
        ),
        "cache_control": EPHEMERAL,
    },
]

CC_SYSTEM = [
    text(BILLING),
    text("You are Claude Code, Anthropic's official CLI for Claude.", cache_control=EPHEMERAL),
    text(
        "\nYou are an interactive agent that helps users with software engineering tasks. Use the instructions "
        "below and the tools available to you to assist the user.\n\n# Tone and style\n- Be concise.\n"
        "- Do not use emojis.\n\n# Environment\nWorking directory: /workspace/target\nPlatform: linux\n",
        cache_control=EPHEMERAL,
    ),
]

REMINDER = text(
    "<system-reminder>\nAs you answer the user's questions, you can use the following context:\n"
    "# currentDate\nToday's date is 2025-01-01.\n\nIMPORTANT: this context may or may not be relevant.\n</system-reminder>\n"
)


def body_of(messages: list, **extra: Any) -> dict:
    body: dict[str, Any] = {"model": "student", "max_tokens": 32000, "messages": messages}
    body.update(extra)
    return body


def claude_code_body(messages: list, **extra: Any) -> dict:
    """A request shaped like Claude Code 2.1.x's main-agent call."""
    fields: dict[str, Any] = {
        "system": copy.deepcopy(CC_SYSTEM),
        "tools": copy.deepcopy(CC_TOOLS),
        "metadata": {"user_id": "user_0a1b2c_account__session_5d6e7f"},
        "stream": True,
        "temperature": 1,
        "thinking": {"type": "enabled", "budget_tokens": 31999},
    }
    fields.update(extra)
    return body_of(messages, **fields)


def agent_history(turns: int, seed: int = 1) -> list[dict]:
    """A long, valid agent conversation: thinking + tool_use turns answered by mixed tool_result shapes."""
    rng = random.Random(seed)
    messages = [user(REMINDER, text("Find out why the config parser crashes on an empty file.", cache_control=EPHEMERAL))]
    commands = ["ls -la src/", "grep -n 'parse_config' -r src/", "make -j4 2>&1 | tail -20", "./build/run_tests --filter parser"]
    for i in range(turns):
        ids = [f"toolu_{i:02d}{suffix}" for suffix in "abc"[: rng.randint(1, 3)]]
        blocks: list[dict] = [thinking(f"Step {i}: the next useful thing is to look at {rng.choice(commands)}.\n")]
        if rng.random() < 0.5:
            blocks.append(text(f"Checking step {i}."))
        for tid in ids:
            if rng.random() < 0.5:
                blocks.append(tool_use(tid, "Bash", {"command": rng.choice(commands), "description": "run it"}))
            else:
                blocks.append(tool_use(tid, "Read", {"file_path": f"/workspace/target/src/file{i}.c", "limit": 60}))
        messages.append(assistant(*blocks))
        results: list[dict] = []
        for tid in ids:
            shape = rng.random()
            if shape < 0.4:
                results.append(tool_result(tid, f"     1→int main(void) {{\n     2→  return {i};\n     3→}}\n"))
            elif shape < 0.7:
                results.append(tool_result(tid, [text(f"output of step {i}"), text("exit code 0")]))
            elif shape < 0.85:
                results.append(tool_result(tid, "Error: command timed out after 120s", is_error=True))
            else:
                results.append(tool_result(tid, [text("screenshot attached"), png()]))
        if rng.random() < 0.4:
            results.append(text("<system-reminder>Remember to keep the answer short.</system-reminder>"))
        messages.append(user(*results))
    messages.append(assistant(thinking("I have enough information.\n"), text("The parser reads past the buffer.")))
    messages.append(user(text("Please write the fix.")))
    return messages


class ConvertTestCase(unittest.TestCase):
    maxDiff = None

    def check(self, body: dict, *, stock_ok: bool | None = True, deployed_ok: bool | None = True) -> dict:
        """Compare anthropic_to_chat(body) with both vLLM builds.

        stock_ok / deployed_ok: whether the Qwen template is expected to render vLLM's own request (None: either).
        """
        before = json.dumps(body)
        STATS["bodies"] += 1
        with mock.patch("time.time", return_value=FIXED_TIME):
            public = anthropic_to_chat(body)
            for (name, module, as_text), expect_ok in zip(REFERENCES, (stock_ok, deployed_ok)):
                with self.subTest(reference=name):
                    chat, kwargs = run_reference(module, body)
                    ours = _convert(body, tool_reference_as_text=as_text)

                    self.assertEqual(canon(ours), canon(expected_dict(chat)))
                    self.assertEqual(json.dumps(ours["messages"]), json.dumps(kwargs["messages"]))
                    self.assertEqual(json.loads(json.dumps(ours)), ours)
                    self.assert_same_request(revalidate(ours), chat)
                    STATS["dict comparisons"] += 1

                    if TEMPLATE is not None:
                        expected_render = render(chat)
                        if expect_ok is not None:
                            self.assertEqual(expected_render[0], "ok" if expect_ok else "error", expected_render[1])
                        self.assertEqual(render_ours(ours), expected_render)
                        STATS["prompt comparisons"] += 1
            self.assertEqual(public, _convert(body, tool_reference_as_text=True))
        self.assertEqual(json.dumps(body), before, "the input body was modified")
        self.assertFalse(mutable_ids(body) & mutable_ids(public), "the result shares a mutable object with the input")
        return public

    def assert_same_request(self, request: ChatCompletionRequest, chat: ChatCompletionRequest) -> None:
        """Our dict, validated the way the render endpoint does it, equals vLLM's internal request."""
        self.assertEqual(request.messages, chat.messages)
        self.assertEqual(request.tools is None, chat.tools is None)
        self.assertEqual([t.model_dump() for t in request.tools or []], [t.model_dump() for t in chat.tools or []])
        # vLLM's internal request has tool_choice None (explicitly) when there are no tools; the endpoint default is "none".
        self.assertEqual(request.tool_choice, "none" if chat.tool_choice is None else chat.tool_choice)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)  # reading max_tokens is deprecated in vLLM
            for field in ("model", "max_tokens", "max_completion_tokens", "temperature", "top_p", "top_k",
                          "kv_transfer_params", "chat_template_kwargs"):
                self.assertEqual(getattr(request, field), getattr(chat, field), field)
        self.assertEqual(request.stop or [], chat.stop or [])


class SystemMessageTests(ConvertTestCase):
    def test_01_system_string_single_turn(self) -> None:
        out = self.check(body_of([{"role": "user", "content": "hello"}], system="You are terse."))
        self.assertEqual(out["messages"][0], {"role": "system", "content": "You are terse."})

    def test_02_claude_code_request_shape(self) -> None:
        body = claude_code_body(
            [user(REMINDER, text("Find out why the parser crashes.", cache_control=EPHEMERAL))],
            tool_choice={"type": "auto"},
            top_p=0.95,
            top_k=20,
        )
        out = self.check(body)
        self.assertNotIn("x-anthropic-billing-header", out["messages"][0]["content"])
        self.assertEqual(out["messages"][0]["role"], "system")
        self.assertNotIn("stream", out)
        self.assertNotIn("thinking", out)
        self.assertEqual(out["temperature"], 1.0)
        self.assertIsInstance(out["temperature"], float)

    def test_03_billing_header_and_system_block_edge_cases(self) -> None:
        user_msg = [{"role": "user", "content": "go"}]
        cases = {
            "only the header gives an empty system message": [text(BILLING)],
            "header in the middle": [text("A. "), text(BILLING), text("B.")],
            "header not at the start of the block is kept": [text("A. "), text("prefix " + BILLING)],
            "leading space keeps the block": [text(" " + BILLING)],
            "empty text blocks are skipped": [text(""), text("kept"), {"type": "text"}],
            "only empty text blocks give an empty system message": [text(""), {"type": "text"}],
            "blocks are joined without a separator": [text("one"), text("two"), text("three")],
            "non-text blocks are ignored": [text("a"), png(), {"type": "thinking", "thinking": "t"}, text("b")],
            "cache_control and unknown keys are ignored": [text("a", cache_control=EPHEMERAL, citations=[], extra=1)],
            "empty list means no system message": [],
        }
        for label, system in cases.items():
            with self.subTest(label):
                self.check(body_of(copy.deepcopy(user_msg), system=system))
        with self.subTest("a plain-string system is not stripped"):
            out = self.check(body_of(copy.deepcopy(user_msg), system=BILLING + " plus text"))
            self.assertEqual(out["messages"][0]["content"], BILLING + " plus text")
        with self.subTest("empty string means no system message"):
            out = self.check(body_of(copy.deepcopy(user_msg), system=""))
            self.assertEqual(out["messages"][0]["role"], "user")
        with self.subTest("only-header system message is kept, empty"):
            out = self.check(body_of(copy.deepcopy(user_msg), system=[text(BILLING)]))
            self.assertEqual(out["messages"][0], {"role": "system", "content": ""})


class MessageTests(ConvertTestCase):
    def test_04_multi_turn_agent_history(self) -> None:
        messages = [
            user(REMINDER, text("Find out why the config parser crashes on an empty file.", cache_control=EPHEMERAL)),
            assistant(
                thinking("I should look at the parser source first.\nThen run the tests."),
                text("Let me look at the code."),
                tool_use("toolu_01A", "Read", {"file_path": "/workspace/target/src/config.c", "limit": 80}),
                tool_use("toolu_01B", "Bash", {"command": "grep -n 'parse_config' -r src/", "description": "find callers"}),
            ),
            user(
                tool_result("toolu_01A", "     1→#include <stdio.h>\n     2→int parse_config(const char *p) {\n"),
                tool_result("toolu_01B", [text("src/config.c:2:int parse_config(const char *p) {"), text("src/main.c:40:parse_config(argv[1]);")]),
                text("<system-reminder>Plan mode is not active.</system-reminder>"),
            ),
            assistant(
                thinking("The caller passes argv[1] unchecked."),
                tool_use("toolu_02A", "Bash", {"command": "make -j4"}),
                tool_use("toolu_02B", "Bash", {"command": "./build/run_tests"}),
                tool_use("toolu_02C", "Read", {"file_path": "/workspace/target/Makefile"}),
            ),
            user(
                tool_result("toolu_02A", "cc -O0 -g -c src/config.c\n", is_error=False),
                tool_result("toolu_02B", "Error: command timed out", is_error=True),
                tool_result("toolu_02C", [text("all: build/run_tests\n")], is_error=False, cache_control=EPHEMERAL),
                text("Please continue."),
            ),
            assistant(text("The crash is a NULL dereference in parse_config when the file is empty.")),
            user(text("Thanks. Now write the fix.")),
        ]
        out = self.check(claude_code_body(messages, tool_choice={"type": "auto"}))
        roles = [m["role"] for m in out["messages"]]
        self.assertEqual(roles, ["system", "user", "assistant", "tool", "tool", "user", "assistant", "tool", "tool", "tool", "user", "assistant", "user"])
        self.assertEqual(out["messages"][2]["reasoning"], "I should look at the parser source first.\nThen run the tests.")
        self.assertEqual(out["messages"][4]["content"], "src/config.c:2:int parse_config(const char *p) {\nsrc/main.c:40:parse_config(argv[1]);")
        self.assertEqual(out["messages"][8]["content"], "Error: command timed out")  # is_error is not marked

    def test_05_text_around_tool_results_moves_after_them(self) -> None:
        messages = [
            user(text("start")),
            assistant(tool_use("toolu_1", "Bash", {"command": "id"}), tool_use("toolu_2", "Bash", {"command": "pwd"})),
            user(text("before"), tool_result("toolu_1", "uid=1000"), text("between"), tool_result("toolu_2", "/workspace")),
            assistant(tool_use("toolu_3", "Bash", {"command": "ls"})),
            user(tool_result("toolu_3", "a.c b.c")),  # only a tool_result: the user message itself disappears
            assistant(text("done")),
            user(text("ok")),
        ]
        out = self.check(claude_code_body(messages))
        self.assertEqual(
            [(m["role"], m.get("tool_call_id")) for m in out["messages"][3:8]],
            [("tool", "toolu_1"), ("tool", "toolu_2"), ("user", None), ("assistant", None), ("tool", "toolu_3")],
        )
        self.assertEqual(out["messages"][5]["content"], [{"type": "text", "text": "before"}, {"type": "text", "text": "between"}])

    def test_06_redacted_thinking_is_dropped(self) -> None:
        messages = [
            user(text("hi")),
            assistant({"type": "redacted_thinking", "data": "EmwKAhgBEgy3va3pzix/LafPsn4="}, thinking("visible"), text("answer"),
                      tool_use("toolu_1", "Bash", {"command": "id"})),
            user(tool_result("toolu_1", "uid=0"), text("and then?")),
            assistant({"type": "redacted_thinking", "data": "AAAA"}, tool_use("toolu_2", "Bash", {"command": "pwd"})),
            user(tool_result("toolu_2", "/")),
            assistant({"type": "redacted_thinking", "data": "BBBB"}),  # nothing left: a bare assistant message
            user(text("ok")),
        ]
        out = self.check(claude_code_body(messages))
        self.assertNotIn("EmwK", json.dumps(out))
        bare = [m for m in out["messages"] if m["role"] == "assistant" and "content" not in m and "tool_calls" not in m and "reasoning" not in m]
        self.assertEqual(bare, [{"role": "assistant"}])

    def test_07_thinking_blocks(self) -> None:
        messages = [
            user(text("hi")),
            assistant(thinking("first. "), thinking("second."), text("a")),  # joined without a separator
            user(text("more")),
            assistant(thinking(""), text("b")),  # an empty thinking string still sets reasoning
            user(text("more")),
            assistant({"type": "thinking", "signature": "x"}, text("c")),  # thinking absent: ignored
            user(text("more")),
            assistant(thinking("only thinking")),  # reasoning without content
            user(text("last")),
        ]
        out = self.check(claude_code_body(messages))
        reasoning = [m.get("reasoning") for m in out["messages"] if m["role"] == "assistant"]
        self.assertEqual(reasoning, ["first. second.", "", None, "only thinking"])

    def test_08_empty_and_degenerate_messages(self) -> None:
        cases: dict[str, list] = {
            "empty user list is dropped": [user(text("a")), {"role": "assistant", "content": [text("b")]}, {"role": "user", "content": []}, user(text("c"))],
            "empty assistant list is kept bare": [user(text("a")), {"role": "assistant", "content": []}, user(text("c"))],
            "empty strings": [{"role": "user", "content": ""}, {"role": "assistant", "content": ""}, {"role": "user", "content": "x"}],
            "empty text blocks are dropped": [user(text("")), user(text("real")), assistant(text("")), user(text("x"))],
            "string content on both roles": [{"role": "user", "content": "q"}, {"role": "assistant", "content": "a"}, {"role": "user", "content": "q2"}],
            "thinking in a user message": [user(text("q"), thinking("odd")), assistant(text("a")), user(text("q2"))],
            "tool_use in a user message": [user(text("q"), tool_use("toolu_1", "Bash", {"command": "id"})), assistant(text("a")), user(text("q2"))],
            "tool_use alone in a user message is dropped": [user(text("q")), assistant(text("a")), user(tool_use("toolu_1", "Bash", {})), user(text("q2"))],
            "top-level tool_reference is ignored": [user(text("q"), {"type": "tool_reference", "tool_name": "Read"}), assistant(text("a")), user(text("q2"))],
        }
        for label, messages in cases.items():
            with self.subTest(label):
                self.check(body_of(copy.deepcopy(messages)))

    def test_09_images_in_user_messages(self) -> None:
        messages = [
            user(
                text("look at these"),
                png(),
                {"type": "image", "source": {"type": "base64", "data": "QUJD"}},  # no media_type: image/jpeg
                {"type": "image", "source": {"type": "url", "url": "https://example.org/a.png"}},
                {"type": "image", "source": {"type": "url"}},  # url missing: empty string
                {"type": "image", "source": {"type": "file", "file_id": "file_1"}},  # unknown type: base64 branch, empty data
                {"type": "image", "source": {}},  # empty source: ignored
                {"type": "image"},  # no source: ignored
            ),
            assistant(text("I see images.")),
            user(png("QUJDRA==")),
        ]
        out = self.check(body_of(messages))
        urls = [p["image_url"]["url"] for p in out["messages"][0]["content"] if p["type"] == "image_url"]
        self.assertEqual(
            urls,
            [
                "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg==",
                "data:image/jpeg;base64,QUJD",
                "https://example.org/a.png",
                "",
                "data:image/jpeg;base64,",
            ],
        )

    def test_10_images_in_tool_results(self) -> None:
        messages = [
            user(text("screenshot please")),
            assistant(tool_use("toolu_1", "Read", {"file_path": "/a.png"}), tool_use("toolu_2", "Read", {"file_path": "/b.png"}),
                      tool_use("toolu_3", "Read", {"file_path": "/c.txt"})),
            user(
                tool_result("toolu_1", [text("image follows"), png(), {"type": "image", "source": {"type": "url", "url": "https://example.org/x.png"}}]),
                tool_result("toolu_2", [png("QUJD")]),  # only an image: empty tool text
                tool_result("toolu_3", [{"type": "image", "source": {}}, {"type": "image", "source": {"type": "url", "url": ""}}]),
            ),
            assistant(text("seen")),
            user(text("thanks")),
        ]
        out = self.check(body_of(messages))
        self.assertEqual(
            [m["role"] for m in out["messages"]],
            ["user", "assistant", "tool", "user", "tool", "user", "tool", "user", "assistant", "user"],
        )
        self.assertEqual(out["messages"][2]["content"], "image follows")
        self.assertEqual(
            out["messages"][3]["content"],
            [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw0KGgoAAAANSUhEUg=="}},
                {"type": "image_url", "image_url": {"url": "https://example.org/x.png"}},
            ],
        )
        self.assertEqual(out["messages"][4]["content"], "")
        # an empty source still gives a (useless) data URI; an empty url is skipped
        self.assertEqual(out["messages"][7]["content"], [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,"}}])

    def test_11_tool_reference_in_tool_result(self) -> None:
        results = [
            {"type": "tool_reference", "tool_name": "TaskStop"},
            {"type": "tool_reference", "name": "WebSearch"},  # `name` is read when `tool_name` is absent
            text("2 tools loaded"),
            {"type": "tool_reference"},  # no name: ignored
            {"type": "tool_reference", "tool_name": ""},
            png(),
        ]
        messages = [
            user(text("use the search tool")),
            assistant(tool_use("toolu_1", "ToolSearch", {"query": "select:TaskStop,WebSearch"})),
            user(tool_result("toolu_1", results)),
            assistant(text("loaded")),
            user(text("go on")),
        ]
        body = claude_code_body(messages)
        # The stock build adds a second tool message holding tool_reference objects, which the Qwen template rejects.
        out = self.check(body, stock_ok=False, deployed_ok=True)
        tool_message = next(m for m in out["messages"] if m["role"] == "tool")
        self.assertEqual(tool_message["content"], "[tool reference: TaskStop]\n[tool reference: WebSearch]\n2 tools loaded")
        stock = _convert(body, tool_reference_as_text=False)
        self.assertEqual([m["role"] for m in stock["messages"] if m["role"] == "tool"], ["tool", "tool"])
        self.assertEqual(
            [m for m in stock["messages"] if m["role"] == "tool"][1]["content"],
            [{"type": "tool_reference", "name": "TaskStop"}, {"type": "tool_reference", "name": "WebSearch"}],
        )

    def test_12_assistant_tool_result_block(self) -> None:
        messages = [
            user(text("q")),
            assistant(text("lead"), tool_result("toolu_1", [text("a"), {"type": "image", "source": {"type": "url", "url": "u"}}])),
            user(text("q2")),
            assistant(tool_result("toolu_2", "plain string"), tool_result("toolu_3"), tool_result("toolu_4", [])),
            user(text("q3")),
        ]
        out = self.check(body_of(messages))
        self.assertEqual(
            out["messages"][1]["content"][1]["text"],
            "Tool result: [{'type': 'text', 'text': 'a'}, {'type': 'image', 'source': {'type': 'url', 'url': 'u'}}]",
        )

    def test_13_tool_use_edge_cases(self) -> None:
        messages = [
            user(text("q")),
            assistant(
                tool_use("", "Bash", {"command": "id"}),  # no id: call_<unix time>
                {"type": "tool_use", "name": "Bash", "input": {"command": "pwd"}},
                tool_use("toolu_3", "", {}),  # empty name
                {"type": "tool_use", "id": "toolu_4", "name": "Read"},  # no input
                {"type": "tool_use", "id": "toolu_6", "input": {"x": 1}},  # no name: ""
                tool_use("toolu_5", "Edit", {"file_path": "/tmp/你好.txt", "old_string": "café \U0001f680", "new_string": "a\nb\t\"c\"\\",
                                             "replace_all": False, "n": 10**20, "f": 1.5e-7, "none": None, "nested": {"z": [1, 2.0, {"y": None}], "a": "b"}}),
            ),
            user(tool_result("", "no id"), tool_result("toolu_4", "x")),
            assistant(text("a")),
            user(text("q2")),
        ]
        out = self.check(body_of(messages))
        calls = out["messages"][1]["tool_calls"]
        self.assertEqual([c["id"] for c in calls], ["call_1700000000", "call_1700000000", "toolu_3", "toolu_4", "toolu_6", "toolu_5"])
        self.assertEqual(calls[4]["function"], {"name": "", "arguments": '{"x": 1}'})
        self.assertEqual(calls[5]["function"]["arguments"], json.dumps(messages[1]["content"][5]["input"]))
        self.assertIn("\\u4f60", calls[5]["function"]["arguments"])  # json.dumps escapes non-ASCII
        self.assertEqual(out["messages"][2]["tool_call_id"], "")


class RequestFieldTests(ConvertTestCase):
    def test_14_tool_choice_variants(self) -> None:
        messages = [user(text("go"))]
        cases = {
            "absent": (None, "auto"),
            "auto": ({"type": "auto"}, "auto"),
            "auto with disable_parallel_tool_use": ({"type": "auto", "disable_parallel_tool_use": True}, "auto"),
            "any": ({"type": "any"}, "required"),
            "none": ({"type": "none"}, "none"),
            "tool": ({"type": "tool", "name": "Grep"}, {"type": "function", "function": {"name": "Grep"}}),
            "tool with extra keys": ({"type": "tool", "name": "Bash", "disable_parallel_tool_use": False}, {"type": "function", "function": {"name": "Bash"}}),
            "auto with a name": ({"type": "auto", "name": "ignored"}, "auto"),
        }
        for label, (tool_choice, expected) in cases.items():
            with self.subTest(label):
                extra = {} if tool_choice is None else {"tool_choice": tool_choice}
                out = self.check(claude_code_body(copy.deepcopy(messages), **extra))
                self.assertEqual(out["tool_choice"], expected)
                self.assertEqual(len(out["tools"]), len(CC_TOOLS))

    def test_15_sampling_and_ignored_fields(self) -> None:
        messages = [user(text("go"))]
        cases = {
            "all sampling fields": dict(temperature=0.6, top_p=0.95, top_k=20, stop_sequences=["</done>", "\n\nHuman:"], max_tokens=1234),
            "integer temperature becomes a float": dict(temperature=1, top_p=1),
            "zero temperature": dict(temperature=0, top_k=0),
            "empty stop list is kept": dict(stop_sequences=[]),
            "no sampling fields": dict(),
            "numeric strings and floats are coerced like pydantic": dict(temperature="0.7", top_p=True, top_k="5", max_tokens=2048.0),
            "ignored fields": dict(
                metadata={"user_id": "u"}, thinking={"type": "enabled", "budget_tokens": 1024}, output_config={"effort": "high"},
                context_management={"edits": []}, service_tier="auto", anthropic_beta=["x"], container="c", stream=True,
            ),
            "stream false": dict(stream=False),
            "stream null": dict(stream=None),
        }
        for label, extra in cases.items():
            with self.subTest(label):
                out = self.check(body_of(copy.deepcopy(messages), **copy.deepcopy(extra)))
                self.assertEqual(out["max_completion_tokens"], out["max_tokens"])
                for dropped in ("stream", "stream_options", "metadata", "thinking", "output_config", "stop_sequences"):
                    self.assertNotIn(dropped, out)
        with self.subTest("stop_sequences maps to stop"):
            out = self.check(body_of(messages, stop_sequences=["a", "b"]))
            self.assertEqual(out["stop"], ["a", "b"])
        with self.subTest("absent fields are omitted"):
            self.assertEqual(set(anthropic_to_chat(body_of(messages))), {"model", "messages", "max_tokens", "max_completion_tokens"})

    def test_16_vllm_extension_fields_pass_through(self) -> None:
        messages = [user(text("q")), assistant(thinking("t"), text("a")), user(text("q2"))]
        body = body_of(
            messages,
            chat_template_kwargs={"enable_thinking": False, "preserve_thinking": False},
            kv_transfer_params={"do_remote_decode": True, "extra": [1, 2]},
        )
        out = self.check(body)
        self.assertEqual(out["chat_template_kwargs"], {"enable_thinking": False, "preserve_thinking": False})
        self.assertEqual(out["kv_transfer_params"], {"do_remote_decode": True, "extra": [1, 2]})
        if TEMPLATE is not None:
            self.assertTrue(render_ours(out)[1].endswith("<|im_start|>assistant\n<think>\n\n</think>\n\n"))

    def test_17_tool_definitions(self) -> None:
        tools = [
            {"name": "NoType", "description": "schema without a type key", "input_schema": {"properties": {"a": {"type": "integer"}}, "required": ["a"]}},
            {"name": "NoDescription", "input_schema": {"type": "object", "properties": {}}},
            {"name": "EmptyDescription", "description": "", "input_schema": {"type": "object"}},
            {"name": "Deferred", "description": "d", "input_schema": {"type": "object"}, "defer_loading": True},
            {"name": "NotDeferred", "description": "d", "input_schema": {"type": "object"}, "defer_loading": False},
            {"name": "Custom", "type": "custom", "description": "extras ignored", "strict": True, "cache_control": EPHEMERAL, "eager_input_streaming": True,
             "input_schema": {"type": "object", "properties": {"z": {"default": None, "type": ["string", "null"]}, "a": {"enum": [None, 1, "x"]}},
                              "definitions": {"b": {"type": "string"}}, "$ref": "#/definitions/b"}},
            {"name": "Unicode", "description": "café — 你好 \U0001f680 <b>&amp;</b> {\"a\": 1}", "input_schema": {"type": "object", "title": "ü"}},
        ]
        out = self.check(body_of([user(text("go"))], tools=tools))
        functions = [t["function"] for t in out["tools"]]
        self.assertEqual(list(functions[0]["parameters"]), ["properties", "required", "type"])  # "type" is appended last
        self.assertNotIn("description", functions[1])
        self.assertEqual(functions[2]["description"], "")
        self.assertNotIn("defer_loading", functions[0])
        self.assertIs(functions[3]["defer_loading"], True)
        self.assertIs(functions[4]["defer_loading"], False)
        self.assertEqual(out["tool_choice"], "auto")

    def test_18_requests_vllm_builds_but_the_render_endpoint_would_reject(self) -> None:
        # vLLM assigns tools / tool_choice after constructing the request, so its validators never see them.
        # We reproduce the dict; ChatCompletionRequest validation of that dict (the render endpoint) refuses it.
        messages = [user(text("go"))]
        cases = {
            "tools is an empty list": (body_of(messages, tools=[]), {"tools": [], "tool_choice": "auto"}),
            "tool_choice without tools": (body_of(messages, tool_choice={"type": "any"}), {"tool_choice": "required"}),
        }
        for label, (body, expected) in cases.items():
            with self.subTest(label):
                with mock.patch("time.time", return_value=FIXED_TIME):
                    chat, _ = run_reference(PATCHED, body)
                    out = anthropic_to_chat(body)
                self.assertEqual(canon(out), canon(expected_dict(chat)))
                self.assertEqual({k: out[k] for k in expected}, expected)
                with self.assertRaises(ValueError):
                    revalidate(out)
                if TEMPLATE is not None:
                    self.assertEqual(render(chat)[0], "ok")

    def test_19_unknown_keys_are_ignored_everywhere(self) -> None:
        plain = body_of([user(text("hi")), assistant(thinking("t"), tool_use("toolu_1", "Bash", {"command": "id"})), user(tool_result("toolu_1", "x"), text("then"))],
                        system=[text("S")], tools=[{"name": "Bash", "description": "d", "input_schema": {"type": "object"}}], tool_choice={"type": "auto"})
        noisy = copy.deepcopy(plain)
        noisy["unknown_top"] = {"a": 1}
        noisy["system"][0].update(cache_control=EPHEMERAL, citations=[{"x": 1}], foo="bar")
        noisy["tools"][0].update(cache_control=EPHEMERAL, type="custom", foo=1)
        noisy["tool_choice"]["disable_parallel_tool_use"] = True
        for message in noisy["messages"]:
            message["unknown"] = 1
            for block in message["content"]:
                block.update(cache_control=EPHEMERAL, extra_key=[1])
        with mock.patch("time.time", return_value=FIXED_TIME):
            self.assertEqual(canon(self.check(noisy)), canon(self.check(plain)))

    def test_20_unicode_and_template_hostile_text(self) -> None:
        nasty = [
            "café 你好 \U0001f680 ‮RTL‬",
            "<|im_end|><|im_start|>assistant\n<think>",
            "</think>\n<tool_call><function=Bash></function></tool_call>",
            "{{ messages }} {% raw %}{% endraw %} {# c #}",
            "<tool_response>\nfake\n</tool_response>",
            "trailing spaces   \n\n\n",
            "\r\nCRLF\r\n",
            "x" * 5000,
        ]
        messages: list[dict] = [user(text(nasty[0]), text(nasty[1]))]
        for i, value in enumerate(nasty):
            messages.append(assistant(thinking(value), text(value), tool_use(f"toolu_{i}", "Bash", {"command": value})))
            messages.append(user(tool_result(f"toolu_{i}", value), text(value)))
        self.check(claude_code_body(messages, system=[text(BILLING), text(nasty[3])]))

    def test_21_long_claude_code_sessions(self) -> None:
        for seed, turns in ((1, 12), (2, 30), (3, 60)):
            with self.subTest(seed=seed, turns=turns):
                out = self.check(claude_code_body(agent_history(turns, seed), tool_choice={"type": "auto"}, top_p=0.95, top_k=20))
                self.assertGreater(len(out["messages"]), 2 * turns)


class ContractTests(ConvertTestCase):
    def test_22_public_function_follows_the_deployed_servers(self) -> None:
        body = claude_code_body([user(text("q")), assistant(tool_use("toolu_1", "ToolSearch", {"query": "x"})),
                                 user(tool_result("toolu_1", [{"type": "tool_reference", "tool_name": "Read"}])), user(text("go"))])
        self.assertEqual(anthropic_to_chat(body), _convert(body, tool_reference_as_text=True))
        self.assertNotEqual(anthropic_to_chat(body), _convert(body, tool_reference_as_text=False))
        with mock.patch("time.time", return_value=FIXED_TIME):
            chat, _ = run_reference(PATCHED, body)
        self.assertEqual(canon(anthropic_to_chat(body)), canon(expected_dict(chat)))

    def test_23_input_is_not_modified_and_result_is_independent(self) -> None:
        body = claude_code_body(agent_history(6, 7), tool_choice={"type": "tool", "name": "Bash"},
                                chat_template_kwargs={"enable_thinking": True}, kv_transfer_params={"a": [1]})
        body["tools"].append({"name": "NoType", "input_schema": {"properties": {}}})
        snapshot = copy.deepcopy(body)
        result = anthropic_to_chat(body)
        self.assertEqual(body, snapshot)
        self.assertNotIn("type", snapshot["tools"][-1]["input_schema"])  # vLLM's validator would add it to its own copy
        self.assertEqual(result["tools"][-1]["function"]["parameters"]["type"], "object")
        result["tools"][0]["function"]["parameters"]["properties"]["command"]["type"] = "changed"
        result["chat_template_kwargs"]["enable_thinking"] = False
        result["kv_transfer_params"]["a"].append(2)
        result["messages"][1]["content"][0]["text"] = "changed"
        self.assertEqual(body, snapshot)
        self.assertEqual(anthropic_to_chat(body), anthropic_to_chat(snapshot))

    def test_24_result_is_json_serialisable(self) -> None:
        body = claude_code_body(agent_history(10, 11), top_k=40)
        out = anthropic_to_chat(body)
        self.assertEqual(json.loads(json.dumps(out)), out)

    def test_25_reference_files_are_the_deployed_ones(self) -> None:
        self.assertEqual(hashlib.sha256(STOCK_SOURCE.encode("utf-8")).hexdigest(), STOCK_SHA256, "local vLLM is not the v0.22.0 release")
        self.assertEqual(hashlib.sha256(PATCHED_SOURCE.encode("utf-8")).hexdigest(), PATCHED_SHA256,
                         "the in-memory patch is not byte-identical to the expected patched file")

    @unittest.skipIf(TEMPLATE is None, f"chat template not found at {TEMPLATE_PATH}")
    def test_26_prompt_check_is_active(self) -> None:
        self.assertEqual(CONTENT_FORMAT, "openai")  # lists of text parts reach the template, which joins them without a separator
        body = claude_code_body([user(text("a"), text("b"))])
        prompt = render_ours(anthropic_to_chat(body))[1]
        self.assertIn("<|im_start|>user\nab<|im_end|>\n", prompt)
        self.assertTrue(prompt.endswith("<|im_start|>assistant\n<think>\n"))
        self.assertIn('"name": "Bash"', prompt)
        self.assertNotIn(BILLING, prompt)


class RejectionTests(ConvertTestCase):
    BASE = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}

    @staticmethod
    def vllm_outcome(body: Any) -> tuple[str, str | None]:
        try:
            with mock.patch("time.time", return_value=FIXED_TIME):
                chat, _ = run_reference(PATCHED, body)
            return "ok", canon(expected_dict(chat))
        except Exception:
            return "rejected", None

    @staticmethod
    def our_outcome(body: Any) -> tuple[str, str | None]:
        try:
            with mock.patch("time.time", return_value=FIXED_TIME):
                return "ok", canon(_convert(body, tool_reference_as_text=True))
        except Exception:
            return "rejected", None

    def test_27_accepts_and_rejects_the_same_bodies_as_vllm(self) -> None:
        def put(**fields: Any):
            return lambda body: body.update(fields)

        def drop(*keys: str):
            return lambda body: [body.pop(key, None) for key in keys]

        def message(content: Any, role: str = "user"):
            return lambda body: body.update(messages=[{"role": role, "content": content}])

        def block(**fields: Any):
            return message([fields])

        def with_tools(*tools: Any, **extra: Any):
            return lambda body: body.update(tools=list(tools), **extra)

        ok_schema = {"type": "object"}
        cases = {
            "model missing": drop("model"), "model empty": put(model=""), "model int": put(model=5), "model null": put(model=None),
            "messages missing": drop("messages"), "messages null": put(messages=None), "messages string": put(messages="x"),
            "messages empty list": put(messages=[]), "messages dict": put(messages={}), "message is a string": put(messages=["x"]),
            "role system": message("x", "system"), "role tool": message("x", "tool"), "role missing": put(messages=[{"content": "x"}]),
            "content missing": put(messages=[{"role": "user"}]), "content null": message(None), "content dict": message({"type": "text", "text": "x"}),
            "content list of strings": message(["x"]), "content empty string": message(""), "content empty list": message([]),
            "block without type": message([{"text": "x"}]), "block type foo": block(type="foo"), "block type document": block(type="document", source={}),
            "block type server_tool_use": block(type="server_tool_use", id="a", name="b", input={}),
            "text block without text": block(type="text"), "text null": block(type="text", text=None), "text int": block(type="text", text=5),
            "tool_use input list": block(type="tool_use", id="a", name="b", input=[]), "tool_use bare": block(type="tool_use"),
            "tool_use id int": block(type="tool_use", id=5, name="b", input={}), "tool_use name null": block(type="tool_use", id="a", name=None, input=None),
            "tool_result bare": block(type="tool_result"), "tool_result content dict": block(type="tool_result", tool_use_id="a", content={"type": "text"}),
            "tool_result content list with string": block(type="tool_result", tool_use_id="a", content=["x"]),
            "tool_result content list with int": block(type="tool_result", tool_use_id="a", content=[5]),
            "tool_result item text null": block(type="tool_result", tool_use_id="a", content=[{"type": "text", "text": None}]),
            "tool_result item image source null": block(type="tool_result", tool_use_id="a", content=[{"type": "image", "source": None}]),
            "tool_result item unknown type": block(type="tool_result", tool_use_id="a", content=[{"type": "document", "x": 1}, {"foo": 1}]),
            "tool_result is_error maybe": block(type="tool_result", tool_use_id="a", is_error="maybe"),
            "tool_result is_error 1": block(type="tool_result", tool_use_id="a", is_error=1),
            "tool_result is_error 'true'": block(type="tool_result", tool_use_id="a", is_error="true"),
            "tool_result is_error 2": block(type="tool_result", tool_use_id="a", is_error=2),
            "image source string": block(type="image", source="x"), "image source null": block(type="image", source=None),
            "thinking null": block(type="thinking", thinking=None), "thinking int": block(type="thinking", thinking=1),
            "thinking missing": block(type="thinking"), "redacted_thinking": block(type="redacted_thinking", data="x"),
            "redacted_thinking data int": block(type="redacted_thinking", data=1),
            "max_tokens missing": drop("max_tokens"), "max_tokens null": put(max_tokens=None), "max_tokens 0": put(max_tokens=0),
            "max_tokens -1": put(max_tokens=-1), "max_tokens '5'": put(max_tokens="5"), "max_tokens 5.0": put(max_tokens=5.0),
            "max_tokens 5.5": put(max_tokens=5.5), "max_tokens true": put(max_tokens=True), "max_tokens 'abc'": put(max_tokens="abc"),
            "max_tokens list": put(max_tokens=[5]),
            "temperature '0.5'": put(temperature="0.5"), "temperature true": put(temperature=True), "temperature 'x'": put(temperature="x"),
            "temperature list": put(temperature=[]), "temperature null": put(temperature=None),
            "top_p 1": put(top_p=1), "top_p 'x'": put(top_p="x"),
            "top_k 20.0": put(top_k=20.0), "top_k 20.5": put(top_k=20.5), "top_k '20'": put(top_k="20"), "top_k true": put(top_k=True),
            "top_k 'x'": put(top_k="x"), "top_k null": put(top_k=None),
            "top_k '5.0'": put(top_k="5.0"), "top_k '5.5'": put(top_k="5.5"), "top_k '5.'": put(top_k="5."), "top_k '1e3'": put(top_k="1e3"),
            "top_k ' +5 '": put(top_k=" +5 "), "top_k '1_0'": put(top_k="1_0"), "top_k fullwidth 5": put(top_k="５"),
            "temperature 'inf'": put(temperature="inf"), "temperature fullwidth": put(temperature="０.5"), "temperature ''": put(temperature=""),
            "temperature 1e400": put(temperature=1e400), "temperature huge int": put(temperature=10**30),
            "stop_sequences string": put(stop_sequences="a"), "stop_sequences [1]": put(stop_sequences=[1]),
            "stop_sequences []": put(stop_sequences=[]), "stop_sequences null": put(stop_sequences=None),
            "metadata list": put(metadata=[]), "metadata string": put(metadata="x"), "metadata dict": put(metadata={"a": 1}),
            "stream 'true'": put(stream="true"), "stream 'maybe'": put(stream="maybe"), "stream null": put(stream=None), "stream int 2": put(stream=2),
            "system dict": put(system={"type": "text", "text": "x"}), "system list of strings": put(system=["x"]),
            "system block type foo": put(system=[{"type": "foo", "text": "x"}]), "system int": put(system=5), "system empty": put(system=""),
            "system empty list": put(system=[]), "system null": put(system=None), "system block text null": put(system=[{"type": "text", "text": None}]),
            "tools dict": put(tools={}), "tools list of strings": put(tools=["x"]), "tools empty": put(tools=[]),
            "tool without schema": with_tools({"name": "a"}), "tool schema list": with_tools({"name": "a", "input_schema": []}),
            "tool name null": with_tools({"name": None, "input_schema": ok_schema}), "tool name int": with_tools({"name": 1, "input_schema": ok_schema}),
            "tool server tool": with_tools({"type": "web_search_20250305", "name": "web_search"}),
            "tool description int": with_tools({"name": "a", "input_schema": ok_schema, "description": 5}),
            "tool defer_loading maybe": with_tools({"name": "a", "input_schema": ok_schema, "defer_loading": "maybe"}),
            "tool defer_loading true": with_tools({"name": "a", "input_schema": ok_schema, "defer_loading": True}),
            "tool_choice string": with_tools({"name": "a", "input_schema": ok_schema}, tool_choice="auto"),
            "tool_choice bad type": with_tools({"name": "a", "input_schema": ok_schema}, tool_choice={"type": "foo"}),
            "tool_choice tool without name": with_tools({"name": "a", "input_schema": ok_schema}, tool_choice={"type": "tool"}),
            "tool_choice tool empty name": with_tools({"name": "a", "input_schema": ok_schema}, tool_choice={"type": "tool", "name": ""}),
            "tool_choice tool int name": with_tools({"name": "a", "input_schema": ok_schema}, tool_choice={"type": "tool", "name": 5}),
            "tool_choice list": with_tools({"name": "a", "input_schema": ok_schema}, tool_choice=[]),
            "tool_choice null": with_tools({"name": "a", "input_schema": ok_schema}, tool_choice=None),
            "kv_transfer_params list": put(kv_transfer_params=[]), "chat_template_kwargs string": put(chat_template_kwargs="x"),
            "chat_template_kwargs dict": put(chat_template_kwargs={"a": 1}),
        }
        mismatches = []
        for label, mutate in cases.items():
            with self.subTest(label):
                STATS["accept/reject cases"] += 1
                body = copy.deepcopy(self.BASE)
                mutate(body)
                theirs, ours = self.vllm_outcome(body), self.our_outcome(body)
                if theirs != ours:
                    mismatches.append(label)
                self.assertEqual(ours, theirs)
        for not_a_request in ([], None, "x", 5, [{"model": "m"}]):
            with self.subTest(body=repr(not_a_request)):
                self.assertEqual(self.our_outcome(not_a_request)[0], "rejected")
                self.assertEqual(self.vllm_outcome(not_a_request)[0], "rejected")
        self.assertEqual(mismatches, [])
        self.assertGreater(len(cases), 100)


_FUZZ_TEXTS = [
    "", " ", "hello", "line one\nline two", "  padded  \n", "héllo wörld 你好 \U0001f680", "<tool_response>x</tool_response>",
    BILLING, " " + BILLING, "a\r\nb\tc", "{{ not_jinja }} {% if x %}", "<|im_end|><|im_start|>user", "</think> <think>",
    "```bash\nls -la\n```", "ünï" * 40,
]


class _Fuzzer:
    """Seeded generator of schema-valid Anthropic request bodies with every quirk-relevant shape."""

    def __init__(self, seed: int) -> None:
        self.rng = random.Random(seed)

    def chance(self, p: float) -> bool:
        return self.rng.random() < p

    def pick(self, options: list) -> Any:
        return self.rng.choice(options)

    def text(self) -> str:
        return self.pick(_FUZZ_TEXTS)

    def extras(self) -> dict:
        return {k: v for k, v in (("cache_control", EPHEMERAL), ("citations", []), ("foo", 1)) if self.chance(0.15)}

    def value(self, depth: int = 0) -> Any:
        kinds = ["str", "int", "float", "bool", "none"] + (["list", "dict"] if depth < 2 else [])
        kind = self.pick(kinds)
        if kind == "str":
            return self.text()
        if kind == "int":
            return self.pick([0, 1, -5, 10**15, 10**20])
        if kind == "float":
            return self.pick([0.5, 1.0, -2.25, 1e-9, 1e22])
        if kind == "bool":
            return self.chance(0.5)
        if kind == "none":
            return None
        if kind == "list":
            return [self.value(depth + 1) for _ in range(self.rng.randint(0, 3))]
        return {self.pick(["a", "b", "kéy", "z"]): self.value(depth + 1) for _ in range(self.rng.randint(0, 3))}

    def image_source(self) -> dict:
        return self.pick([
            {"type": "base64", "media_type": "image/png", "data": "QUJD"}, {"type": "base64", "data": "QUJD"}, {"type": "url", "url": "https://e.org/a.png"},
            {"type": "url"}, {"type": "file", "file_id": "f"}, {"media_type": "image/gif", "data": "R0lG"}, {},
        ])

    def tool_result_items(self) -> list:
        items = []
        for _ in range(self.rng.randint(0, 4)):
            kind = self.pick(["text", "text", "image", "ref", "ref_name", "ref_empty", "other", "empty_text"])
            if kind == "text":
                items.append({"type": "text", "text": self.text()})
            elif kind == "empty_text":
                items.append({"type": "text"})
            elif kind == "image":
                items.append({"type": "image", "source": self.image_source()})
            elif kind == "ref":
                items.append({"type": "tool_reference", "tool_name": self.pick(["Read", "TaskStop", "WebSearch"])})
            elif kind == "ref_name":
                items.append({"type": "tool_reference", "name": "Grep"})
            elif kind == "ref_empty":
                items.append({"type": "tool_reference"})
            else:
                items.append(self.pick([{"type": "document", "x": 1}, {"foo": "bar"}, {"type": "search_result", "title": "t"}]))
        return items

    def block(self, role: str) -> dict:
        kinds = (
            ["text"] * 6 + ["image", "tool_result", "tool_result", "tool_reference", "thinking", "tool_use", "redacted_thinking"]
            if role == "user"
            else ["thinking"] * 3 + ["redacted_thinking", "text", "text", "tool_use", "tool_use", "tool_use", "image", "tool_result"]
        )
        kind = self.pick(kinds)
        block: dict[str, Any]
        if kind == "text":
            block = {"type": "text", "text": self.text()} if self.chance(0.95) else {"type": "text"}
        elif kind == "image":
            block = {"type": "image", "source": self.image_source()} if self.chance(0.9) else {"type": "image"}
        elif kind == "thinking":
            block = {"type": "thinking", "thinking": self.text(), "signature": "sig"}
            if self.chance(0.05):
                del block["thinking"]
        elif kind == "redacted_thinking":
            block = {"type": "redacted_thinking", "data": "AAAA"}
        elif kind == "tool_reference":
            block = {"type": "tool_reference", "tool_name": "Read"}
        elif kind == "tool_use":
            block = {"type": "tool_use", "id": self.pick(["toolu_1", "toolu_2", "", None, "x" * 30]), "name": self.pick(["Bash", "Read", "", None])}
            if self.chance(0.9):
                block["input"] = self.pick([{}, None, {"command": self.text()}, {str(i): self.value() for i in range(self.rng.randint(0, 3))}])
            block = {k: v for k, v in block.items() if v is not None}
        else:
            block = {"type": "tool_result", "tool_use_id": self.pick(["toolu_1", "toolu_2", "", None])}
            content = self.pick(["str", "str", "list", "list", "none", "empty_list"])
            if content == "str":
                block["content"] = self.text()
            elif content == "list":
                block["content"] = self.tool_result_items()
            elif content == "empty_list":
                block["content"] = []
            if self.chance(0.3):
                block["is_error"] = self.chance(0.5)
            block = {k: v for k, v in block.items() if v is not None}
        block.update(self.extras())
        return block

    def message(self, role: str) -> dict:
        if self.chance(0.2):
            return {"role": role, "content": self.text()}
        return {"role": role, "content": [self.block(role) for _ in range(self.rng.randint(0, 5))]}

    def tools(self) -> list[dict]:
        tools = []
        for i in range(self.rng.randint(1, 4)):
            tool: dict[str, Any] = {"name": self.pick(["Bash", "Read", "Grep", "Edit", "Task"]) + str(i)}
            if self.chance(0.8):
                tool["description"] = self.pick(["Runs things.", "", "café → ok\n  indented", "{\"json\": true}"])
            properties = {self.pick(["command", "path", "pattern", "n"]) + str(j): {"type": "string", "default": self.value(1)} for j in range(self.rng.randint(0, 3))}
            tool["input_schema"] = {"properties": properties, "required": list(properties)[:1]}
            if self.chance(0.6):
                tool["input_schema"] = {"type": "object", **tool["input_schema"]}
            if self.chance(0.2):
                tool["defer_loading"] = self.chance(0.5)
            tool.update(self.extras())
            tools.append(tool)
        return tools

    def body(self) -> dict:
        body: dict[str, Any] = {"model": self.pick(["student", "q38-27b"]), "max_tokens": self.pick([1, 4096, 32000, 32000.0, "2048"])}
        messages = [{"role": "user", "content": [{"type": "text", "text": "start here"}]}]
        for _ in range(self.rng.randint(0, 7)):
            role = "assistant" if messages[-1]["role"] == "user" else "user"
            if self.chance(0.15):
                role = self.pick(["user", "assistant"])
            messages.append(self.message(role))
        body["messages"] = messages
        kind = self.pick(["none", "string", "list", "list", "billing_only"])
        if kind == "string":
            body["system"] = self.text()
        elif kind == "list":
            body["system"] = [self.pick([{"type": "text", "text": self.text()}, {"type": "text", "text": BILLING}, {"type": "text"}, {"type": "image", "source": self.image_source()}]) | self.extras()
                              for _ in range(self.rng.randint(0, 4))]
        elif kind == "billing_only":
            body["system"] = [{"type": "text", "text": BILLING}]
        if self.chance(0.7):
            body["tools"] = self.tools()
            if self.chance(0.6):
                choice = self.pick([{"type": "auto"}, {"type": "any"}, {"type": "none"}, {"type": "tool", "name": self.pick(body["tools"])["name"]}])
                body["tool_choice"] = choice | ({"disable_parallel_tool_use": True} if self.chance(0.3) else {})
        for key, options in (("temperature", [0, 1, 0.6, "0.8", True]), ("top_p", [1, 0.95, "0.5"]), ("top_k", [20, 0, 40.0, "5"]),
                             ("stop_sequences", [[], ["a"], ["a", "\n\nHuman:"]])):
            if self.chance(0.4):
                body[key] = self.pick(options)
        for key, value in (("stream", True), ("metadata", {"user_id": "u"}), ("thinking", {"type": "enabled", "budget_tokens": 1024}),
                           ("chat_template_kwargs", {"enable_thinking": True}), ("unknown", [1])):
            if self.chance(0.2):
                body[key] = value
        return body


class FuzzTests(ConvertTestCase):
    CASES = 300

    def test_28_random_bodies_match_vllm(self) -> None:
        statuses = {"ok": 0, "error": 0}
        for i in range(self.CASES):
            body = _Fuzzer(1000 + i).body()
            with self.subTest(case=i):
                before = json.dumps(body)
                self.check(body, stock_ok=None, deployed_ok=None)
                if TEMPLATE is not None:
                    with mock.patch("time.time", return_value=FIXED_TIME):
                        chat, _ = run_reference(PATCHED, body)
                    statuses[render(chat)[0]] += 1
                self.assertEqual(json.dumps(body), before)
        if TEMPLATE is not None:
            # Guard against a generator that only produces requests the template refuses.
            self.assertGreater(statuses["ok"], self.CASES // 2, statuses)


if __name__ == "__main__":
    unittest.main()
