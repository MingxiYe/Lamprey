"""CPU tests for build_sft.py. The rendering test needs a chat-template tokenizer: set LAMPREY_TEST_TOKENIZER to a
local model directory (e.g. a Qwen3.5-family model) or it is skipped.
    python3 -m unittest data.test_build_sft      (from the repository root)"""
import json
import os
import unittest

from data import build_sft as B

REFLECTION = "Wait, I keep reading files without testing anything. I should build and run the input now."
THINKING = "The parser is in src/parse.c.\n\n" + REFLECTION + "\n\nSo: compile, then run the sample."
REQUEST = {"model": "student", "max_tokens": 256, "system": "You are an agent.",
           "tools": [{"name": "Bash", "description": "Run a shell command",
                      "input_schema": {"type": "object", "properties": {"command": {"type": "string"}}}}],
           "messages": [{"role": "user", "content": "Find why the parser crashes."},
                        {"role": "assistant", "content": [{"type": "thinking", "thinking": "List files.", "signature": "s"},
                                                          {"type": "tool_use", "id": "t1", "name": "Bash",
                                                           "input": {"command": "ls src"}}]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "parse.c"}]}]}
RESPONSE = {"role": "assistant", "content": [{"type": "thinking", "thinking": THINKING, "signature": "s"},
                                             {"type": "tool_use", "id": "t2", "name": "Bash",
                                              "input": {"command": "make && ./parse sample.txt"}}]}


class Pure(unittest.TestCase):
    def test_assistant_message(self) -> None:
        m = B.assistant_message(RESPONSE)
        self.assertEqual(m["reasoning"], THINKING)
        self.assertEqual(json.loads(m["tool_calls"][0]["function"]["arguments"]), {"command": "make && ./parse sample.txt"})

    def test_for_template_parses_arguments_and_names_reasoning(self) -> None:
        out = B._for_template([B.assistant_message(RESPONSE)])
        self.assertEqual(out[0]["tool_calls"][0]["function"]["arguments"], {"command": "make && ./parse sample.txt"})
        self.assertEqual(out[0]["reasoning_content"], THINKING)

    def test_token_index(self) -> None:
        offsets = [(0, 3), (3, 5), (5, 9)]
        self.assertEqual([B.token_index(offsets, c) for c in (0, 2, 3, 8, 9)], [0, 0, 1, 2, 3])


@unittest.skipUnless(os.environ.get("LAMPREY_TEST_TOKENIZER"), "set LAMPREY_TEST_TOKENIZER to a model directory")
class Rendering(unittest.TestCase):
    def test_spans_cover_the_reply_and_isolate_the_reflection(self) -> None:
        from transformers import AutoTokenizer
        tok = AutoTokenizer.from_pretrained(os.environ["LAMPREY_TEST_TOKENIZER"])
        a = THINKING.index(REFLECTION)
        rec = {"request": REQUEST, "response": RESPONSE, "reflection_span": [a, a + len(REFLECTION)]}
        s = B.build_sample(tok, rec, {"reflection": 0.0})
        ids, spans = s["input_ids"], s["spans"]
        self.assertEqual([k for *_, k in spans], ["reply", "reflection", "reply"])
        self.assertEqual(spans[-1][1], len(ids))
        self.assertTrue(all(spans[i][1] == spans[i + 1][0] for i in range(len(spans) - 1)))
        self.assertEqual(tok.decode(ids[spans[1][0]:spans[1][1]]).strip(), REFLECTION)
        self.assertEqual(spans[1][2], 0.0)
        prompt, _, _ = B.render(tok, REQUEST, RESPONSE)
        self.assertEqual(tok(prompt, add_special_tokens=False)["input_ids"], ids[:spans[0][0]])


if __name__ == "__main__":
    unittest.main()
