"""Differential tests: teacher_proxy.qwen_tools.extract_tool_calls against vLLM 0.22's own qwen3_xml tool parser.

Run from proxy/ with a Python that has vLLM (only these tests import vLLM, never the module):

    CUDA_VISIBLE_DEVICES="" timeout 600 python -m unittest -v tests.test_qwen_tools

The reference is `Qwen3XMLToolParser(tokenizer, request.tools).extract_tool_calls(text, request)`, built the way
the server builds it. The tokenizer is a stub because the parser never uses it. Every case compares the exact
`arguments` string (not only json.loads of it), the call names and order, and `content`. Named cases also pin the
parsed values, so a vLLM upgrade that changes behaviour fails here with a readable message.

QWEN_TOOLS_FUZZ_N (default 1500) sets the number of random texts per seed in the fuzz tests.

vLLM behaviour that the module reproduces on purpose, each pinned by the named test:
  - the whole text goes through vLLM's streaming state machine as one chunk
  - a value equal to `null` in any case: string -> "", integer/number/boolean -> empty slot `{"timeout": }`
    (test_null_string_becomes_empty_string, test_null_integer_leaves_empty_slot, test_null_boolean_*)
  - a value that does not fit its type is written raw and unquoted, so `arguments` is not valid JSON
    (test_integer_with_text_is_written_raw, test_number_nan_is_written_raw)
  - boolean is true only for "true" in any case; number 5.0 becomes 5; float('inf') aborts the rest of the call
  - the type comes from the top-level `type` of the property: anyOf, oneOf, a type list, `Integer`, a missing
    property, a `true` schema and an unknown tool all give string (test_type_lookup_*, test_unknown_*)
  - array values (always) and object values with a container char and a single quote go through
    ast.literal_eval; JSON true/false/null makes it fall back to the raw text, newlines included, as a string
    (test_todowrite_*, test_object_*, test_array_*)
  - one leading and one trailing newline of a value are removed, other whitespace stays; CR and CRLF become LF
  - text before the first call is content (whitespace-only included); text between calls is attached to the next
    call; text after the last call is dropped; a dangling tag prefix at the end (`<tool_c`) is dropped
  - `<function=...>` without `<tool_call>` still makes a call; the attribute form `<function name="X">` makes none
  - an unclosed parameter, function or tool_call is closed by the next tag or the end of the text; a missing
    `</function>` leaves the JSON without its closing brace; truncated text gives truncated `arguments`, except
    that a truncated call is closed properly when an earlier call in the same text had end tags (vLLM checks
    the whole text for `</function>`, not the unprocessed tail)
  - tool-format tags inside a value end or split it (test_markup_inside_value_*); characters XML forbids (ESC,
    NUL) make that value empty (test_control_character_*)
  - a parameter name is written into the JSON unescaped; a repeated parameter is written twice
"""
from __future__ import annotations

import ast
import copy
import json
import logging
import os
import random
import subprocess
import sys
import unittest
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

try:
    from vllm.entrypoints.openai.chat_completion.protocol import ChatCompletionRequest
    from vllm.entrypoints.openai.engine.serving import OpenAIServing
    from vllm.reasoning.qwen3_reasoning_parser import Qwen3ReasoningParser
    from vllm.tool_parsers.qwen3xml_tool_parser import Qwen3XMLToolParser
    NO_VLLM = None
except Exception as exc:  # without the repo venv the differential tests are skipped, the module checks still run
    NO_VLLM = f"vLLM is not importable ({exc!r}); run with a Python environment that has vLLM installed"

needs_vllm = unittest.skipIf(NO_VLLM is not None, NO_VLLM or "")

from teacher_proxy.qwen_tools import extract_tool_calls  # noqa: E402

logging.getLogger("vllm").setLevel(logging.CRITICAL)
logging.raiseExceptions = False

FUZZ_N = int(os.environ.get("QWEN_TOOLS_FUZZ_N", "1500"))

_warnings_scope = warnings.catch_warnings()


def setUpModule():
    _warnings_scope.__enter__()
    warnings.simplefilter("ignore", SyntaxWarning)  # ast.literal_eval on odd values, in vLLM and in the module alike


def tearDownModule():
    _warnings_scope.__exit__(None, None, None)


# ---------------------------------------------------------------- tools


def _tool(name, props, required=()):
    return {"type": "function", "function": {
        "name": name, "description": f"{name} tool",
        "parameters": {"type": "object", "properties": props, "required": list(required),
                       "additionalProperties": False, "$schema": "http://json-schema.org/draft-07/schema#"}}}


_S, _I, _N, _B = {"type": "string"}, {"type": "integer"}, {"type": "number"}, {"type": "boolean"}
_TODO_ITEM = {"type": "object", "properties": {
    "content": _S, "status": {"type": "string", "enum": ["pending", "in_progress", "completed"]}, "activeForm": _S},
    "required": ["content", "status", "activeForm"], "additionalProperties": False}

# Claude Code's tools as vLLM's Anthropic endpoint hands them to the chat request (timeout/offset/limit as integer).
CC_TOOLS = [
    _tool("Bash", {"command": _S, "description": _S, "timeout": _I, "run_in_background": _B}, ["command"]),
    _tool("Read", {"file_path": _S, "offset": _I, "limit": _I}, ["file_path"]),
    _tool("Edit", {"file_path": _S, "old_string": _S, "new_string": _S, "replace_all": _B},
          ["file_path", "old_string", "new_string"]),
    _tool("Write", {"file_path": _S, "content": _S}, ["file_path", "content"]),
    _tool("Grep", {"pattern": _S, "path": _S, "glob": _S,
                   "output_mode": {"type": "string", "enum": ["content", "files_with_matches", "count"]},
                   "-B": _N, "-A": _N, "-C": _N, "-n": _B, "-i": _B, "type": _S, "head_limit": _N, "offset": _N,
                   "multiline": _B}, ["pattern"]),
    _tool("Glob", {"pattern": _S, "path": _S}, ["pattern"]),
    _tool("TodoWrite", {"todos": {"type": "array", "items": _TODO_ITEM}}, ["todos"]),
    _tool("Task", {"description": _S, "prompt": _S, "subagent_type": _S}, ["description", "prompt", "subagent_type"]),
]

# One property per typing rule of vLLM's parser (repair_param_type / _convert_param_value).
ZOO = _tool("Zoo", {
    "s": _S, "i": _I, "n": _N, "b": _B, "o": {"type": "object"}, "a": {"type": "array"},
    "any": {"anyOf": [_I, {"type": "null"}]}, "oneof": {"oneOf": [_S, _I]}, "tlist": {"type": ["integer", "null"]},
    "enum_only": {"enum": ["a", "b"]}, "ref": {"$ref": "#/$defs/thing"}, "cap": {"type": "Integer"},
    "i64": {"type": "int64"}, "dbl": {"type": "double"}, "nulltype": {"type": "null"}, "notdict": True,
    "lst": {"type": "list"}, "dct": {"type": "dict"}, "arr": {"type": "arr"}, "seq": {"type": "sequence"},
    "u": {"type": "uint"}, "short": {"type": "short"}, "fl": {"type": "float"}, "bool": {"type": "bool"},
    "bin": {"type": "binary"}, "txt": {"type": "text"}, "str": {"type": "str"},
    "nested": {"type": "object", "properties": {"k": _I}},
})
NO_PARAMETERS = {"type": "function", "function": {"name": "NoParameters"}}
NULL_PARAMETERS = {"type": "function", "function": {"name": "NullParameters", "parameters": None}}
EMPTY_PARAMETERS = {"type": "function", "function": {"name": "EmptyParameters", "parameters": {}}}
NO_PROPERTIES = {"type": "function", "function": {"name": "NoProperties", "parameters": {"type": "object"}}}
NULL_PROPERTIES = {"type": "function", "function": {"name": "NullProperties",
                                                     "parameters": {"type": "object", "properties": None}}}
DUP_FIRST = _tool("Dup", {"v": _I})
DUP_SECOND = _tool("Dup", {"v": _S})
ALL_TOOLS = CC_TOOLS + [ZOO, NO_PARAMETERS, NULL_PARAMETERS, EMPTY_PARAMETERS, NO_PROPERTIES, DUP_FIRST, DUP_SECOND]


# ---------------------------------------------------------------- reference


class _StubTokenizer:
    def get_vocab(self):
        return {"<think>": 1, "</think>": 2, "<tool_call>": 3, "</tool_call>": 4}


_REQUESTS: dict[int, ChatCompletionRequest] = {}


def _request(tools):
    key = id(tools)
    if key not in _REQUESTS:
        _REQUESTS[key] = ChatCompletionRequest(
            model="stub", messages=[{"role": "user", "content": "hi"}], tools=copy.deepcopy(tools) or None)
    return _REQUESTS[key]


def vllm_extract(text, tools):
    """(calls, content) from vLLM's own parser, built like the server builds it."""
    request = _request(tools)
    info = Qwen3XMLToolParser(_StubTokenizer(), request.tools).extract_tool_calls(text, request)
    return [{"name": c.function.name, "arguments": c.function.arguments} for c in info.tool_calls], info.content


# ---------------------------------------------------------------- text builders


def call(name, *params):
    """One tool call in the layout Qwen3 emits."""
    body = "".join(f"<parameter={key}>\n{value}\n</parameter>\n" for key, value in params)
    return f"<tool_call>\n<function={name}>\n{body}</function>\n</tool_call>"


LEAD = "\n\n"  # what follows </think>


class Raw(str):
    """An expected `arguments` string that is not valid JSON; compared verbatim."""


ANY = object()


def _canon(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False)  # keeps true != 1


def _loads(text):
    try:
        return "json", json.loads(text)
    except ValueError:
        return "invalid", text


LONG_BASH = "\n".join(
    ["set -euo pipefail", "cd /workspace/project && mkdir -p build out", "for f in src/*.c; do",
     '  gcc -O2 -Wall -I include -c "$f" -o "build/$(basename "$f" .c).o" 2>&1 | tee -a build.log', "done",
     "cat > run_tests.sh <<'EOF'", "#!/bin/bash",
     'if [ "$1" -lt 3 ] && [ -f out/a.out ]; then echo "<ok>"; fi', "EOF"]
    + [f"echo 'line {i}: v=$(({i}*{i})) <tag{i}> & done' >> out/log.txt || true  # 走查 {i}" for i in range(300)])
EDIT_OLD = "def add(a, b):\n    return a + b  # <-- fix me\n"
EDIT_NEW = 'def add(a, b):\n    """Add two numbers."""\n    return a + b\n'
PY_FILE = ('import re\n\n\ndef f(s):\n\tif s < 3 and s > 1:\n\t\treturn "q\\n" + \'x\' + "\\\\"\n'
           '# 你好 🌍 é\nprint(f"{s!r} <= 3")\n')
HTML = '<html>\n<body><div class="x">hi &amp; bye</div>\n<script>if (a < b && c > d) { x = "<p>"; }</script></body>\n</html>'
TODOS = [{"content": "Read the parser", "status": "in_progress", "activeForm": "Reading the parser"},
         {"content": "Write the tests", "status": "pending", "activeForm": "Writing the tests"}]
TODOS_JSON = json.dumps(TODOS)
TODOS_PRETTY = json.dumps(TODOS, indent=2)
PROMPT = "Investigate the crash in parse_header().\n\nSteps:\n1. Read src/hdr.c\n2. Check 'len < 0' paths\n\nReport back <500 words."


# ---------------------------------------------------------------- named cases

CASES: list[tuple] = []  # (test name, text, tools, expected calls, expected content)


def case(name, text, calls=None, content=ANY, tools=ALL_TOOLS):
    CASES.append((name, text, tools, calls, content))


# realistic Claude Code calls
case("bash_basic", LEAD + call("Bash", ("command", "ls -la /tmp"), ("description", "List files")),
     [("Bash", {"command": "ls -la /tmp", "description": "List files"})], LEAD)
case("bash_integer_and_boolean", LEAD + call("Bash", ("command", "sleep 1"), ("timeout", "120000"),
                                              ("run_in_background", "true")),
     [("Bash", {"command": "sleep 1", "timeout": 120000, "run_in_background": True})], LEAD)
case("bash_false_and_zero", call("Bash", ("command", "true"), ("timeout", "0"), ("run_in_background", "False")),
     [("Bash", {"command": "true", "timeout": 0, "run_in_background": False})], None)
case("bash_very_long_multiline_command", LEAD + call("Bash", ("command", LONG_BASH), ("description", "Build it")),
     [("Bash", {"command": LONG_BASH, "description": "Build it"})], LEAD)
case("read_offset_limit", LEAD + call("Read", ("file_path", "/src/main.c"), ("offset", "100"), ("limit", "50")),
     [("Read", {"file_path": "/src/main.c", "offset": 100, "limit": 50})], LEAD)
case("edit_multiline_strings", LEAD + call("Edit", ("file_path", "/src/calc.py"), ("old_string", EDIT_OLD),
                                            ("new_string", EDIT_NEW), ("replace_all", "false")),
     [("Edit", {"file_path": "/src/calc.py", "old_string": EDIT_OLD, "new_string": EDIT_NEW,
                "replace_all": False})], LEAD)
case("write_python_file", LEAD + call("Write", ("file_path", "/tmp/t.py"), ("content", PY_FILE)),
     [("Write", {"file_path": "/tmp/t.py", "content": PY_FILE})], LEAD)
case("write_html_file", LEAD + call("Write", ("file_path", "/tmp/a.html"), ("content", HTML)),
     [("Write", {"file_path": "/tmp/a.html", "content": HTML})], LEAD)
case("grep_many_optional_parameters", LEAD + call(
    "Grep", ("pattern", r"\bfoo\(.*\)\s*<[a-z]+>"), ("path", "/src"), ("glob", "*.c"), ("output_mode", "content"),
    ("-B", "3"), ("-A", "2.5"), ("-C", "0"), ("-n", "true"), ("-i", "false"), ("type", "c"), ("head_limit", "20"),
    ("offset", "0"), ("multiline", "True")),
     [("Grep", {"pattern": r"\bfoo\(.*\)\s*<[a-z]+>", "path": "/src", "glob": "*.c", "output_mode": "content",
                "-B": 3, "-A": 2.5, "-C": 0, "-n": True, "-i": False, "type": "c", "head_limit": 20,
                "offset": 0, "multiline": True})], LEAD)
case("glob_basic", LEAD + call("Glob", ("pattern", "**/*.rs"), ("path", "/repo")),
     [("Glob", {"pattern": "**/*.rs", "path": "/repo"})], LEAD)
case("task_with_multiline_prompt", LEAD + call("Task", ("description", "Find the crash"), ("prompt", PROMPT),
                                                ("subagent_type", "general-purpose")),
     [("Task", {"description": "Find the crash", "prompt": PROMPT, "subagent_type": "general-purpose"})], LEAD)
case("todowrite_array_of_objects", LEAD + call("TodoWrite", ("todos", TODOS_JSON)), [("TodoWrite", {"todos": TODOS})], LEAD)
case("todowrite_pretty_printed_json", LEAD + call("TodoWrite", ("todos", TODOS_PRETTY)),
     [("TodoWrite", {"todos": TODOS})], LEAD)
case("todowrite_python_literal", LEAD + call("TodoWrite", ("todos", repr(TODOS))), [("TodoWrite", {"todos": TODOS})], LEAD)
case("todowrite_json_boolean_falls_back_to_string",
     LEAD + call("TodoWrite", ("todos", '[{"content": "x", "done": true}]')),
     [("TodoWrite", {"todos": '\n[{"content": "x", "done": true}]\n'})], LEAD)
case("todowrite_empty_array", LEAD + call("TodoWrite", ("todos", "[]")), [("TodoWrite", {"todos": []})], LEAD)
case("todowrite_broken_array_is_a_string", LEAD + call("TodoWrite", ("todos", "[{")),
     [("TodoWrite", {"todos": "\n[{\n"})], LEAD)
case("todowrite_empty_value_is_a_newline_string", LEAD + "<tool_call>\n<function=TodoWrite>\n<parameter=todos>\n</parameter>\n</function>\n</tool_call>",
     [("TodoWrite", {"todos": "\n"})], LEAD)

# two calls and text around calls
case("two_calls_in_one_turn", LEAD + call("Read", ("file_path", "/src/a.c")) + "\n"
     + call("Bash", ("command", "grep -n main /src/a.c"), ("description", "Find main")),
     [("Read", {"file_path": "/src/a.c"}), ("Bash", {"command": "grep -n main /src/a.c", "description": "Find main"})], LEAD)
case("two_calls_back_to_back", call("Bash", ("command", "a")) + call("Bash", ("command", "b")),
     [("Bash", {"command": "a"}), ("Bash", {"command": "b"})], None)
case("two_edit_calls_with_multiline_strings", LEAD + call(
    "Edit", ("file_path", "/src/a.py"), ("old_string", EDIT_OLD), ("new_string", EDIT_NEW), ("replace_all", "false")) + "\n"
     + call("Edit", ("file_path", "/src/b.py"), ("old_string", "if (a < b) {\n    x();\n}"),
            ("new_string", "if (a <= b) {\n    x();\n    y();\n}"), ("replace_all", "true")),
     [("Edit", {"file_path": "/src/a.py", "old_string": EDIT_OLD, "new_string": EDIT_NEW, "replace_all": False}),
      ("Edit", {"file_path": "/src/b.py", "old_string": "if (a < b) {\n    x();\n}",
                "new_string": "if (a <= b) {\n    x();\n    y();\n}", "replace_all": True})], LEAD)
case("big_turn_text_then_four_calls", "I'll build, write the page, update the plan and check the log.\n\n"
     + call("Bash", ("command", LONG_BASH), ("timeout", "600000")) + "\n"
     + call("Write", ("file_path", "/tmp/a.html"), ("content", HTML)) + "\n"
     + call("TodoWrite", ("todos", TODOS_PRETTY)) + "\n"
     + call("Grep", ("pattern", "error"), ("path", "/workspace/project/build.log"), ("-C", "2"), ("-n", "true")),
     [("Bash", {"command": LONG_BASH, "timeout": 600000}), ("Write", {"file_path": "/tmp/a.html", "content": HTML}),
      ("TodoWrite", {"todos": TODOS}),
      ("Grep", {"pattern": "error", "path": "/workspace/project/build.log", "-C": 2, "-n": True})],
     "I'll build, write the page, update the plan and check the log.\n\n")
case("text_before_call", "I'll check the file first.\n\n" + call("Read", ("file_path", "/a")),
     [("Read", {"file_path": "/a"})], "I'll check the file first.\n\n")
case("text_after_last_call_is_dropped", LEAD + call("Bash", ("command", "ls")) + "\n\nThat is all.",
     [("Bash", {"command": "ls"})], LEAD)
case("text_between_calls_is_attached_to_the_next_call",
     "First.\n\n" + call("Bash", ("command", "a")) + "\n\nthen\n\n" + call("Bash", ("command", "b")) + "\n\nand\n"
     + call("Bash", ("command", "c")) + "\n\nthe end",
     [("Bash", {"command": "a"}), ("Bash", {"command": "b"}), ("Bash", {"command": "c"})],
     "First.\n\n\n\nthen\n\n\n\nand\n")
case("plain_text_without_call", "The root cause is an off-by-one in parse_header().", [],
     "The root cause is an off-by-one in parse_header().")
case("empty_text", "", [], None)
case("whitespace_only_text", "\n\n  \n", [], "\n\n  \n")
case("text_with_unrelated_tags_and_no_call", "Use <b>bold</b> and a < b > c; see </tool_call> and </function>.", [],
     "Use <b>bold</b> and a < b > c; see </tool_call> and </function>.")
case("dangling_tag_prefix_is_dropped", "Done <tool_c", [], "Done ")
case("dangling_function_prefix_is_dropped", "Done <function=", [], "Done ")
case("dangling_lt_is_dropped", "Done <", [], "Done ")
case("function_without_tool_call_wrapper", "<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>",
     [("Bash", {"command": "ls"})], None)
case("tool_call_wrapper_without_function", "<tool_call>\n</tool_call>", [], None)
case("function_without_parameters", "<tool_call>\n<function=Bash>\n</function>\n</tool_call>", [("Bash", {})], None)
case("attribute_form_makes_no_call",
     '<tool_call>\n<function name="Bash">\n<parameter name="command">\nls\n</parameter>\n</function>\n</tool_call>', [], None)

# typing by schema
case("typing_by_schema", LEAD + call(
    "Zoo", ("s", "hello"), ("i", "42"), ("n", "3.14"), ("b", "true"), ("any", "5"), ("oneof", "7"), ("tlist", "5"),
    ("enum_only", "a"), ("ref", "9"), ("cap", "7"), ("i64", "7"), ("dbl", "1.5"), ("nulltype", "x"),
    ("notdict", "x"), ("lst", "[1]"), ("u", "7"), ("short", "7"), ("fl", "1.5"), ("bool", "True"), ("bin", "true"),
    ("txt", "t"), ("str", "s")),
     [("Zoo", {"s": "hello", "i": 42, "n": 3.14, "b": True, "any": "5", "oneof": "7", "tlist": "5", "enum_only": "a",
               "ref": "9", "cap": "7", "i64": 7, "dbl": "1.5", "nulltype": "x", "notdict": "x", "lst": [1],
               "u": 7, "short": 7, "fl": 1.5, "bool": True, "bin": True, "txt": "t", "str": "s"})], LEAD)
case("type_lookup_unknown_parameter_is_string", call("Bash", ("command", "x"), ("timeout", "5"), ("surprise", "5")),
     [("Bash", {"command": "x", "timeout": 5, "surprise": "5"})], None)
case("unknown_tool_parameters_are_strings", call("Nope", ("a", "5"), ("b", "true")),
     [("Nope", {"a": "5", "b": "true"})], None)
case("type_lookup_missing_parameters_schema", call("NoParameters", ("a", "5")) + call("NullParameters", ("a", "5"))
     + call("EmptyParameters", ("a", "5")) + call("NoProperties", ("a", "5")),
     [("NoParameters", {"a": "5"}), ("NullParameters", {"a": "5"}), ("EmptyParameters", {"a": "5"}),
      ("NoProperties", {"a": "5"})], None)
case("type_lookup_null_properties_raises_inside_vllm_and_is_swallowed", call("NullProperties", ("a", "5")), ANY, None)
case("type_lookup_duplicate_tool_name_first_wins", call("Dup", ("v", "5")), [("Dup", {"v": 5})], None)
case("integer_forms", call("Zoo", ("i", "007"), ("u", "+5"), ("short", "-3"), ("i64", "1_000"), ("cap", " 7 ")),
     [("Zoo", {"i": 7, "u": 5, "short": -3, "i64": 1000, "cap": " 7 "})], None)
case("integer_with_text_is_written_raw", call("Bash", ("command", "x"), ("timeout", "abc")),
     [("Bash", Raw('{"command": "x", "timeout": abc}'))], None)
case("integer_float_text_is_written_raw", call("Bash", ("command", "x"), ("timeout", "5.5")),
     [("Bash", Raw('{"command": "x", "timeout": 5.5}'))], None)
case("number_forms", call("Zoo", ("n", "5.0"), ("fl", "1e3"), ("n", "-0.0"), ("n", "2.50")),
     [("Zoo", Raw('{"n": 5, "fl": 1000, "n": 0, "n": 2.5}'))], None)
case("number_nan_is_written_raw", call("Zoo", ("n", "nan")), [("Zoo", Raw('{"n": nan}'))], None)
case("number_inf_aborts_the_rest_of_the_call", call("Zoo", ("n", "inf"), ("s", "after")),
     [("Zoo", Raw('{"n": '))], None)
case("boolean_forms", call("Zoo", ("b", "TRUE"), ("bool", "yes"), ("bin", "1"), ("b", " true")),
     [("Zoo", {"b": False, "bool": False, "bin": False})], None)
case("null_string_becomes_empty_string", call("Zoo", ("s", "null"), ("txt", "NULL"), ("str", "Null"), ("dbl", "null")),
     [("Zoo", {"s": "", "txt": "", "str": "", "dbl": ""})], None)
case("null_integer_leaves_empty_slot", call("Bash", ("command", "x"), ("timeout", "null")),
     [("Bash", Raw('{"command": "x", "timeout": }'))], None)
case("null_first_parameter_leaves_empty_slot", call("Bash", ("timeout", "null"), ("command", "x")),
     [("Bash", Raw('{"timeout": , "command": "x"}'))], None)
case("null_boolean_and_number_leave_empty_slots", call("Zoo", ("b", "null"), ("n", "NULL")),
     [("Zoo", Raw('{"b": , "n": }'))], None)
case("null_inside_text_is_kept", call("Bash", ("command", "null && null")), [("Bash", {"command": "null && null"})], None)
case("empty_values", call("Bash", ("command", ""), ("timeout", "")), [("Bash", Raw('{"command": "", "timeout": }'))], None)
case("object_json_text_is_passed_through", call("Zoo", ("o", '{"k": 1, "z": [1, 2]}'), ("nested", '{"k": "v"}')),
     [("Zoo", {"o": {"k": 1, "z": [1, 2]}, "nested": {"k": "v"}})], None)
case("object_with_single_quotes_goes_through_literal_eval", call("Zoo", ("o", "{'k': 'v', 'n': [1, 2]}")),
     [("Zoo", {"o": {"k": "v", "n": [1, 2]}})], None)
case("object_that_is_not_json_is_written_raw", call("Zoo", ("o", "not an object")),
     [("Zoo", Raw('{"o": not an object}'))], None)
case("array_json_and_python_literals", call("Zoo", ("a", "[1, 2, 3]"), ("lst", "(1, 2)"), ("dct", "{'x': None}"),
                                             ("arr", "['a', \"b\"]"), ("seq", "[]")),
     [("Zoo", {"a": [1, 2, 3], "lst": [1, 2], "dct": {"x": None}, "arr": ["a", "b"], "seq": []})], None)
case("array_that_literal_eval_rejects_becomes_a_string", call("Zoo", ("a", "[1, null]"), ("lst", "{1, 2}"), ("arr", "[x]")),
     [("Zoo", {"a": "\n[1, null]\n", "lst": "\n{1, 2}\n", "arr": "\n[x]\n"})], None)
case("array_nested_deeper_than_the_python_parser_allows", call("Zoo", ("a", "[" * 300 + "]" * 300), ("s", "after")),
     [("Zoo", {"a": "\n" + "[" * 300 + "]" * 300 + "\n", "s": "after"})], None)
case("integer_with_more_digits_than_python_converts", call("Zoo", ("i", "9" * 5000), ("s", "after")),
     [("Zoo", Raw('{"i": ' + "9" * 5000 + ', "s": "after"}'))], None)
case("array_value_with_text_after_closing_bracket", call("Zoo", ("a", "[1] trailing")),
     [("Zoo", {"a": "\n[1] trailing\n"})], None)

# whitespace and newlines inside values
case("one_leading_and_trailing_newline_is_removed", call("Bash", ("command", "ls")), [("Bash", {"command": "ls"})], None)
case("further_newlines_are_kept", "<tool_call>\n<function=Bash>\n<parameter=command>\n\n\nx\n\n\n</parameter>\n</function>\n</tool_call>",
     [("Bash", {"command": "\n\nx\n\n"})], None)
case("spaces_and_tabs_are_kept", call("Bash", ("command", "  \tx \t ")), [("Bash", {"command": "  \tx \t "})], None)
case("value_without_newlines", "<tool_call><function=Bash><parameter=command>ls</parameter></function></tool_call>",
     [("Bash", {"command": "ls"})], None)
case("value_that_is_only_a_newline", "<tool_call>\n<function=Bash>\n<parameter=command>\n\n</parameter>\n</function>\n</tool_call>",
     [("Bash", {"command": ""})], None)
case("crlf_becomes_lf", "<tool_call>\r\n<function=Bash>\r\n<parameter=command>\r\na\r\nb\r\n</parameter>\r\n</function>\r\n</tool_call>",
     [("Bash", {"command": "a\nb"})], None)
case("lone_cr_becomes_lf", call("Bash", ("command", "a\rb")), [("Bash", {"command": "a\nb"})], None)
case("blank_lines_inside_value", call("Write", ("file_path", "/f"), ("content", "a\n\n\nb\n")),
     [("Write", {"file_path": "/f", "content": "a\n\n\nb\n"})], None)
case("value_longer_than_the_expat_buffer", call("Write", ("file_path", "/f"), ("content", "x" * 30000)),
     [("Write", {"file_path": "/f", "content": "x" * 30000})], None)
case("many_lines_longer_than_the_expat_buffer", call("Write", ("file_path", "/f"), ("content", "line of text 0123456789\n" * 3000)),
     [("Write", {"file_path": "/f", "content": "line of text 0123456789\n" * 3000})], None)

# XML-like text, quotes, unicode
case("angle_brackets_in_shell_comparisons", call("Bash", ("command", "if [ $a -lt 3 ] && (( b > c )); then cat < in.txt > out.txt 2>&1; fi")),
     [("Bash", {"command": "if [ $a -lt 3 ] && (( b > c )); then cat < in.txt > out.txt 2>&1; fi"})], None)
case("heredoc", call("Bash", ("command", "cat > t.py <<'EOF'\nprint(1 < 2)\nEOF\npython t.py")),
     [("Bash", {"command": "cat > t.py <<'EOF'\nprint(1 < 2)\nEOF\npython t.py"})], None)
case("entities_stay_literal", call("Bash", ("command", "echo &amp; &lt; &#65; & &foo;")),
     [("Bash", {"command": "echo &amp; &lt; &#65; & &foo;"})], None)
case("cdata_comment_and_processing_instruction", call("Bash", ("command", "x <![CDATA[y]]> <!-- c --> <?xml version='1.0'?>")),
     [("Bash", {"command": "x <![CDATA[y]]> <!-- c --> <?xml version='1.0'?>"})], None)
case("xml_document_in_a_value", call("Write", ("file_path", "/f.xml"), ("content", '<?xml version="1.0"?>\n<root a="1"><item>x</item></root>')),
     [("Write", {"file_path": "/f.xml", "content": '<?xml version="1.0"?>\n<root a="1"><item>x</item></root>'})], None)
case("unknown_tags_inside_value", call("Write", ("file_path", "/f"), ("content", "<a><b>x</b></a><br/><p>")),
     [("Write", {"file_path": "/f", "content": "<a><b>x</b></a><br/><p>"})], None)
case("quotes_and_backslashes", call("Bash", ("command", 'echo "a\\nb" \'c\' \\\\ \t end')),
     [("Bash", {"command": 'echo "a\\nb" \'c\' \\\\ \t end'})], None)
case("json_text_in_a_string_parameter", call("Write", ("file_path", "/f.json"), ("content", '{"a": [1, true, null], "b": "x"}')),
     [("Write", {"file_path": "/f.json", "content": '{"a": [1, true, null], "b": "x"}'})], None)
case("unicode_and_emoji", call("Bash", ("command", "echo '你好 🌍 é' # Ünïcödé")), [("Bash", {"command": "echo '你好 🌍 é' # Ünïcödé"})], None)
case("markup_inside_value_closing_parameter_tag_ends_the_value", call("Bash", ("command", "echo '</parameter>' && ls")),
     [("Bash", {"command": "echo '"})], None)
case("markup_inside_value_tool_call_text_makes_a_second_call",
     call("Write", ("file_path", "/f"), ("content", call("Bash", ("command", "ls")))),
     [("Write", {"file_path": "/f", "content": ""}), ("Bash", {"command": "ls"})], None)
case("markup_inside_value_function_tag_in_a_string", call("Bash", ("command", "x"), ("description", "<function=Foo>")), ANY, None)
case("control_character_empties_the_value", call("Bash", ("command", "echo \x1b[31mred\x1b[0m")),
     [("Bash", {"command": ""})], None)
case("control_character_nul_empties_the_value", call("Bash", ("command", "a\x00b"), ("description", "d")), ANY, None)
case("parameter_name_is_not_escaped", '<tool_call>\n<function=Bash>\n<parameter=a\\b>\nx\n</parameter>\n</function>\n</tool_call>',
     [("Bash", Raw('{"a\\b": "x"}'))], None)
case("parameter_name_with_quote", '<tool_call>\n<function=Bash>\n<parameter=com"mand>\na\n</parameter>\n</function>\n</tool_call>',
     [("Bash", {})], None)
case("repeated_parameter_is_written_twice",
     "<tool_call>\n<function=Bash>\n<parameter=command>\na\n</parameter>\n<parameter=command>\nb\n</parameter>\n</function>\n</tool_call>",
     [("Bash", Raw('{"command": "a", "command": "b"}'))], None)

# malformed and truncated
case("truncated_inside_a_value", LEAD + "<tool_call>\n<function=Bash>\n<parameter=command>\nls -l",
     [("Bash", Raw('{"command": "ls -l'))], LEAD)
case("truncated_right_after_function_open", LEAD + "<tool_call>\n<function=Bash>\n", [("Bash", Raw(""))], LEAD)
case("truncated_inside_a_tag", LEAD + "<tool_call>\n<function=Bash>\n<parameter=comm", [("Bash", Raw(""))], LEAD)
case("truncated_after_first_parameter", LEAD + "<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n",
     [("Bash", Raw('{"command": "ls"'))], LEAD)
case("truncated_second_call_is_closed_because_an_earlier_call_has_end_tags",
     call("Bash", ("command", "a")) + "\n<tool_call>\n<function=Bash>\n<parameter=command>\nb",
     [("Bash", {"command": "a"}), ("Bash", {"command": "b"})], None)
case("truncated_inside_an_array", LEAD + "<tool_call>\n<function=TodoWrite>\n<parameter=todos>\n[{\"content\": \"x\"",
     [("TodoWrite", Raw('{"todos": '))], LEAD)
case("missing_parameter_close_before_next_parameter",
     "<tool_call>\n<function=Bash>\n<parameter=command>\nls\n<parameter=description>\nd\n</parameter>\n</function>\n</tool_call>",
     [("Bash", {"command": "ls", "description": "d"})], None)
case("missing_function_close_leaves_json_without_brace",
     "<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</tool_call>",
     [("Bash", Raw('{"command": "ls"'))], None)
case("missing_tool_call_close", "<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n",
     [("Bash", {"command": "ls"})], None)
case("nested_tool_call_tag", "<tool_call>\n<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>",
     [("Bash", {"command": "ls"})], None)
case("function_inside_function", "<tool_call>\n<function=Bash>\n<function=Read>\n<parameter=file_path>\n/a\n</parameter>\n</function>\n</function>\n</tool_call>",
     ANY, None)
case("stray_end_tags_before_a_call", "</parameter>\n</function>\n</tool_call>\n" + call("Bash", ("command", "ls")),
     [("Bash", {"command": "ls"})], "</parameter>\n</function>\n</tool_call>\n")
case("garbage_between_tags", "<tool_call>\ngarbage\n<function=Bash>\nmore\n<parameter=command>\nls\n</parameter>\nxx\n</function>\n</tool_call>",
     [("Bash", {"command": "ls"})], None)
case("empty_function_name", '<tool_call>\n<function=>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>', ANY, None)
case("parameter_outside_any_call", "<parameter=command>\nls\n</parameter>", [], None)
case("tools_none_types_everything_as_string", call("Bash", ("command", "x"), ("timeout", "5"), ("run_in_background", "true")),
     [("Bash", {"command": "x", "timeout": "5", "run_in_background": "true"})], None, tools=None)
case("tools_empty_list_types_everything_as_string", call("Bash", ("command", "x"), ("timeout", "5")),
     [("Bash", {"command": "x", "timeout": "5"})], None, tools=[])
case("tools_without_the_called_name", call("Bash", ("command", "x"), ("timeout", "5")),
     [("Bash", {"command": "x", "timeout": "5"})], None, tools=[CC_TOOLS[1]])


@needs_vllm
class DifferentialCases(unittest.TestCase):
    """Each named case against vLLM, plus the pinned parsed values."""

    def run_case(self, text, tools, calls, content):
        want_calls, want_content = vllm_extract(text, tools)
        got_calls, got_content = extract_tool_calls(text, tools)
        self.assertEqual(got_calls, want_calls)  # names, order and exact argument strings
        self.assertEqual(got_content, want_content)
        self.assertEqual([(c["name"], _loads(c["arguments"])) for c in got_calls],
                         [(c["name"], _loads(c["arguments"])) for c in want_calls])  # json.loads level
        for c in got_calls:
            self.assertIsInstance(c["name"], str)
            self.assertIsInstance(c["arguments"], str)
        if calls is not ANY:
            self.assertEqual([c["name"] for c in got_calls], [name for name, _ in calls])
            for got, (_, args) in zip(got_calls, calls):
                if isinstance(args, Raw):
                    self.assertEqual(got["arguments"], str(args))
                else:
                    self.assertEqual(_canon(json.loads(got["arguments"])), _canon(args))
        if content is not ANY:
            self.assertEqual(got_content, content)


def _make_test(text, tools, calls, content):
    def test(self):
        self.run_case(text, tools, calls, content)
    return test


for _name, _text, _tools, _calls, _content in CASES:
    setattr(DifferentialCases, f"test_{_name}", _make_test(_text, _tools, _calls, _content))
assert len(CASES) == len({c[0] for c in CASES}), "duplicate case name"


class ModuleChecks(unittest.TestCase):
    """Checks on the module alone; they run without vLLM too."""

    def test_unicode_is_not_escaped(self):
        calls, _ = extract_tool_calls(call("Bash", ("command", "echo 你好 🌍")), CC_TOOLS)
        self.assertIn("你好 🌍", calls[0]["arguments"])
        self.assertNotIn("\\u", calls[0]["arguments"])

    def test_separators_are_vllm_s(self):
        calls, _ = extract_tool_calls(call("Bash", ("command", "a"), ("timeout", "3")), CC_TOOLS)
        self.assertEqual(calls[0]["arguments"], '{"command": "a", "timeout": 3}')

    def test_tool_call_ids_are_not_part_of_the_result(self):
        calls, _ = extract_tool_calls(call("Bash", ("command", "a")) + call("Bash", ("command", "b")), CC_TOOLS)
        self.assertEqual([set(c) for c in calls], [{"name", "arguments"}] * 2)

    def test_typical_turn_has_whitespace_only_content(self):
        calls, content = extract_tool_calls(LEAD + call("Bash", ("command", "ls")), CC_TOOLS)
        self.assertEqual((len(calls), content), (1, "\n\n"))

    def test_none_text_is_treated_as_empty(self):
        self.assertEqual(extract_tool_calls(None, CC_TOOLS), ([], None))  # type: ignore[arg-type]

    def test_tools_are_not_modified(self):
        tools = copy.deepcopy(ALL_TOOLS)
        extract_tool_calls(call("Zoo", ("a", "[1, 2]"), ("i", "3")), tools)
        self.assertEqual(tools, ALL_TOOLS)

    def test_no_state_leaks_between_calls(self):
        a = LEAD + call("Bash", ("command", "ls"), ("timeout", "3"))
        b = "x <tool_c"
        c = "<tool_call>\n<function=Bash>\n<parameter=command>\nls"
        first = [extract_tool_calls(t, CC_TOOLS) for t in (a, b, c, a, c, b)]
        self.assertEqual(first[0], first[3])
        self.assertEqual(first[1], first[5])
        self.assertEqual(first[2], first[4])

    def test_tools_given_as_json_roundtrip_equal(self):
        text = LEAD + call("Bash", ("command", "ls"), ("timeout", "3"))
        self.assertEqual(extract_tool_calls(text, json.loads(json.dumps(CC_TOOLS))), extract_tool_calls(text, CC_TOOLS))

    def test_module_imports_only_the_standard_library(self):
        tree = ast.parse((ROOT / "teacher_proxy" / "qwen_tools.py").read_text())
        names = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names.update(a.name.split(".")[0] for a in node.names)
            elif isinstance(node, ast.ImportFrom) and node.level == 0:
                names.add((node.module or "").split(".")[0])
        self.assertTrue(names)
        self.assertLessEqual(names, set(sys.stdlib_module_names) | {"__future__"})

    def test_importing_the_module_does_not_import_vllm(self):
        code = ("import sys; sys.path.insert(0, %r); import teacher_proxy.qwen_tools as m; "
                "bad = [k for k in sys.modules if k == 'vllm' or k.startswith('vllm.')]; "
                "assert not bad, bad; print(m.extract_tool_calls('x', None))" % str(ROOT))
        out = subprocess.run([sys.executable, "-I", "-c", code], capture_output=True, text=True, timeout=60)
        self.assertEqual(out.returncode, 0, out.stderr)
        self.assertEqual(out.stdout.strip(), "([], 'x')")


# ---------------------------------------------------------------- fuzz

NASTY = ["", " ", "\n", "\n\n", "  lead", "trail  ", "ls -la", 'echo "hi"', "echo 'hi'", "a < b && c > d", "x<y>z",
         '<div class="x">hi</div>', "&amp; &lt; & <", "]]>", "<![CDATA[x]]>", "a]", "]", "]]", "[", "${arr[0]}",
         "line1\nline2\n\nline4", "\r\n", "a\r\nb\r\n", "a\rb", "tab\there", "unicode: 你好 🌍 é", "null", "NULL", "Null",
         "true", "True", "TRUE", "false", "yes", " true", "5", "-3", "+4", "5.0", "5.5", "1e3", "1e400", "abc", "nan",
         "inf", "-inf", "1_000", " 7 ", "٣", "0", "00", "-0", "0.0", "[1, 2, 3]", "[{'a': 1}]", "{'a': [1, 2]}",
         '{"a": 1}', json.dumps(TODOS), '[{"content": "x", "done": true}]', "[true]", "[null]", "(1, 2)", "{1, 2}",
         "'str'", '"s"', "[1,", "[]", "{}", "None", "</parameter>", "</function>", "</tool_call>", "<tool_call>",
         "<function=Bash>", "<parameter=command>", "<parameter=x>y</parameter>", "<function", "<parameter", "<", ">",
         "</", "&", "&#65;", "&#xZZ;", "\x1b[0m", "\x00", "\x0b", "\x7f", "￾", "\U0001F600", "\udfff",
         "back\\slash", 'q"uote', "a\\nb", "x" * 9000, "line of text\n" * 800, "<" * 50, "a>" * 50, "'''", '"""',
         "cat <<'EOF'\nline\nEOF", "echo $(( 1 < 2 ))", "if [ \"$a\" -lt 3 ]; then echo '<ok>'; fi"]
PREFIX = ["", "\n\n", "\n", "I'll check.\n\n", "Let me look at the files first.\n", "text with < and >\n", "<", "<t",
          "<tool", "<tool_call", " ", "Some <b>bold</b> text.\n\n", "&amp;"]
SUFFIX = ["", "\n", "\n\n", "bye", "<tool_c", "<function=", "<", "</tool_call>", "</function>", " trailing text\n"]
PARAMS = {"Bash": ["command", "description", "timeout", "run_in_background"], "Read": ["file_path", "offset", "limit"],
          "Edit": ["file_path", "old_string", "new_string", "replace_all"], "Write": ["file_path", "content"],
          "Grep": list(CC_TOOLS[4]["function"]["parameters"]["properties"]), "TodoWrite": ["todos"],
          "Zoo": list(ZOO["function"]["parameters"]["properties"]), "NoParameters": ["a"], "NullParameters": ["a"],
          "EmptyParameters": ["a"], "NoProperties": ["a"], "NullProperties": ["a"], "Dup": ["v"], "Unknown": ["a", "b"]}
ODD_NAMES = ["", "a b", 'q"x', "a&b", "x<y", "é", "-", "1", "a=b", "p'q"]
FRAGMENTS = ["<", ">", "</", "<tool_call>", "</tool_call>", "<function=", "<function=Bash>", "</function>", "<parameter=",
             "<parameter=command>", "</parameter>", "&", "\r", "\x00", "\n", "\n\n", " ", "]", "]]>", "'", '"', "=", "/"]


def _gen_call(rng):
    name = rng.choice(list(PARAMS))
    parts = []
    wrap = rng.random() < 0.92
    if wrap:
        parts.append("<tool_call>" + ("\n" if rng.random() < 0.9 else ""))
    if rng.random() < 0.93:
        parts.append(f"<function={name}>" + ("\n" if rng.random() < 0.9 else ""))
    else:
        parts.append(f'<function name="{name}">\n')
    for _ in range(rng.choice([0, 1, 1, 2, 2, 3, 4])):
        key = rng.choice(PARAMS[name]) if rng.random() < 0.9 else rng.choice(ODD_NAMES)
        value = rng.choice(NASTY) if rng.random() < 0.75 else rng.choice(NASTY) + rng.choice(NASTY)
        mode = rng.random()
        if mode < 0.85:
            parts.append(f"<parameter={key}>\n{value}\n</parameter>\n")
        elif mode < 0.90:
            parts.append(f"<parameter={key}>{value}</parameter>")
        elif mode < 0.93:
            parts.append(f"<parameter={key}>\n{value}\n")
        elif mode < 0.96:
            parts.append(f"<parameter={key}>\r\n{value}\r\n</parameter>\r\n")
        else:
            parts.append(f"<parameter={key}>\n\n{value}\n\n</parameter>\n")
    if rng.random() < 0.95:
        parts.append("</function>" + ("\n" if rng.random() < 0.9 else ""))
    if wrap and rng.random() < 0.95:
        parts.append("</tool_call>")
    return "".join(parts)


def _mutate(rng, text):
    if not text:
        return text
    r = rng.random()
    if r < 0.30:
        return text[:rng.randrange(len(text) + 1)]
    if r < 0.45:
        a = rng.randrange(len(text))
        return text[:a] + text[min(len(text), a + rng.randrange(1, 40)):]
    if r < 0.60:
        a = rng.randrange(len(text))
        b = min(len(text), a + rng.randrange(1, 60))
        return text[:b] + text[a:b] + text[b:]
    if r < 0.85:
        a = rng.randrange(len(text) + 1)
        return text[:a] + rng.choice(FRAGMENTS) + text[a:]
    return text


def _gen_text(rng):
    if rng.random() < 0.05:
        return "".join(rng.choice(FRAGMENTS + ["a", "b", "x", "Bash", "command"]) for _ in range(rng.randrange(0, 60)))
    out = [rng.choice(PREFIX)]
    for i in range(rng.choice([0, 1, 1, 1, 2, 2, 3])):
        if i:
            out.append(rng.choice(["", "\n", "\n\n", "and then\n", "<", " ", "text <i>x</i>\n"]))
        out.append(_gen_call(rng))
    out.append(rng.choice(SUFFIX))
    text = "".join(out)
    for _ in range(rng.choice([0, 0, 0, 1, 1, 2])):
        text = _mutate(rng, text)
    return text


def _compare_many(test, texts_and_tools):
    bad = []
    for text, tools in texts_and_tools:
        want = vllm_extract(text, tools)
        got = extract_tool_calls(text, tools)
        if got != want:
            bad.append((text, got, want))
    if bad:
        text, got, want = bad[0]
        test.fail(f"{len(bad)} of {len(texts_and_tools)} texts differ from vLLM; first:\n  text: {text[:400]!r}\n"
                  f"  got : {got!r:.600}\n  vllm: {want!r:.600}")


@needs_vllm
class Fuzz(unittest.TestCase):
    def _run_seed(self, seed):
        rng = random.Random(seed)
        items = []
        for _ in range(FUZZ_N):
            tools = ALL_TOOLS if rng.random() < 0.9 else (None if rng.random() < 0.5 else [])
            items.append((_gen_text(rng), tools))
        _compare_many(self, items)

    def test_random_texts_seed_1(self):
        self._run_seed(1)

    def test_random_texts_seed_2(self):
        self._run_seed(2)

    def test_random_texts_seed_3(self):
        self._run_seed(3)

    def test_random_texts_seed_4(self):
        self._run_seed(4)

    def test_every_truncation_of_a_realistic_turn(self):
        full = ("Let me look.\n\n" + call("Bash", ("command", "grep -rn 'a < b' src/ | head"), ("timeout", "30"),
                                          ("run_in_background", "false"))
                + "\n" + call("TodoWrite", ("todos", TODOS_JSON)) + "\n" + call("Read", ("file_path", "/x"), ("limit", "5")))
        _compare_many(self, [(full[:k], ALL_TOOLS) for k in range(len(full) + 1)])

    def test_value_lengths_around_the_expat_buffer(self):
        rng = random.Random(9)
        items = []
        for _ in range(150):
            size = rng.choice([8190, 8191, 8192, 8193, 8200, 16383, 16384, 16385, 24576]) + rng.randrange(-3, 4)
            alphabet = rng.choice(["x", "ab\n", "你好\n", "a<b>&", "é\n\n"])
            value = (alphabet * (size // len(alphabet) + 1))[:size]
            items.append((call("Write", ("file_path", "/f"), ("content", value)) + call("Bash", ("command", value[:50])), ALL_TOOLS))
        _compare_many(self, items)


# ---------------------------------------------------------------- the real server path

@needs_vllm
class ServingLayer(unittest.TestCase):
    """What vLLM's chat endpoint returns for the same raw text (reasoning parser + serving-layer post-processing).

    extract_tool_calls is the tool parser's own result. The server then (non-streaming) turns whitespace-only
    content into None, and when the parser found no call it returns the text after </think> unchanged.
    """

    @staticmethod
    def served(raw, tools):
        request = _request(tools)
        reasoning, content = Qwen3ReasoningParser(_StubTokenizer()).extract_reasoning(raw, request=request)
        calls, content = OpenAIServing._parse_tool_calls_from_content(
            request=request, tokenizer=_StubTokenizer(), enable_auto_tools=True, tool_parser_cls=Qwen3XMLToolParser,
            content=content)
        return reasoning, [{"name": c.name, "arguments": c.arguments} for c in calls or []], content

    def check(self, raw, tools=ALL_TOOLS):
        reasoning, served_calls, served_content = self.served(raw, tools)
        after = raw.partition("</think>")[2]
        calls, content = extract_tool_calls(after, tools)
        self.assertEqual(calls, served_calls)
        if calls:
            expected = None if content is None or content.strip() == "" else content
        else:
            expected = after or None
        self.assertEqual(served_content, expected)
        return reasoning, calls, content, served_content

    def test_typical_turn_server_drops_the_whitespace_content(self):
        raw = "I should list the files.\n</think>\n\n" + call("Bash", ("command", "ls"), ("timeout", "5"))
        reasoning, calls, content, served_content = self.check(raw)
        self.assertEqual(reasoning, "I should list the files.\n")
        self.assertEqual((content, served_content), ("\n\n", None))
        self.assertEqual(json.loads(calls[0]["arguments"]), {"command": "ls", "timeout": 5})

    def test_text_and_call(self):
        self.check("hm\n</think>\n\nChecking.\n\n" + call("Read", ("file_path", "/a"), ("limit", "3")))

    def test_two_calls_and_trailing_text(self):
        self.check("hm\n</think>\n\n" + call("Bash", ("command", "a")) + "\n" + call("Bash", ("command", "b")) + "\n\nbye")

    def test_text_only_turn(self):
        _, calls, content, served_content = self.check("hm\n</think>\n\nThe answer is 42.")
        self.assertEqual((calls, content, served_content), ([], "\n\nThe answer is 42.", "\n\nThe answer is 42."))

    def test_dangling_tag_prefix_is_kept_by_the_server_but_not_by_the_parser(self):
        _, calls, content, served_content = self.check("hm\n</think>\n\nDone <tool_c")
        self.assertEqual((calls, content, served_content), ([], "\n\nDone ", "\n\nDone <tool_c"))

    def test_empty_content_after_think(self):
        _, calls, content, served_content = self.check("hm\n</think>")
        self.assertEqual((calls, content, served_content), ([], None, None))

    def test_truncated_call(self):
        self.check("hm\n</think>\n\n<tool_call>\n<function=Bash>\n<parameter=command>\nls -l")

    def test_malformed_markup_in_value(self):
        self.check("hm\n</think>\n\n" + call("Write", ("file_path", "/f"), ("content", call("Bash", ("command", "ls")))))


if __name__ == "__main__":
    unittest.main()
