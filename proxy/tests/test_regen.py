"""Unit tests for regen.py's pure parts and teacher.py's verdict rules. Synthetic content only.
Run: cd proxy && CUDA_VISIBLE_DEVICES="" python -m unittest -v tests.test_regen
"""
from __future__ import annotations

import unittest

from teacher_proxy import regen
from teacher_proxy.teacher import Verdict, build_prompt, parse_verdict

TOOLS = [{"type": "function", "function": {"name": "Bash", "parameters": {
    "type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}},
         {"type": "function", "function": {"name": "TodoRead", "parameters": {"type": "object", "properties": {}}}}]


def v(reflection: str = "R.", cut_after: str | None = None) -> Verdict:
    return Verdict(stuck=True, level="L1", reflection=reflection, cut_after=cut_after)


class Prefix(unittest.TestCase):
    def test_append_at_end(self) -> None:
        prefix, body, cut, span = regen.build_prefix("Plan A.\nTry it.\n", v("Hmm, wrong axis."), close_think=False)
        self.assertEqual(prefix, "Plan A.\nTry it.\n\nHmm, wrong axis.\n\n")
        self.assertEqual((body[span[0]:span[1]], cut), ("Hmm, wrong axis.", False))

    def test_cut_at_last_occurrence_inside_the_window(self) -> None:
        _, body, cut, _ = regen.build_prefix("a. b. a. c.", v(cut_after="a."), close_think=False)
        self.assertEqual((body, cut), ("a. b. a.\n\nR.", True))
        _, body, cut, _ = regen.build_prefix("a. b.", v(cut_after="zzz"), close_think=False)
        self.assertEqual((body, cut), ("a. b.\n\nR.", False))
        # a snippet that occurs only before the part the teacher saw is not used
        _, body, cut, _ = regen.build_prefix("Let me check. " + "x" * 50, v(cut_after="Let me check."),
                                             close_think=False, window=20)
        self.assertFalse(cut)

    def test_empty_thinking_and_close_think(self) -> None:
        prefix, body, _, span = regen.build_prefix("", v("  R.  "), close_think=True)
        self.assertEqual((prefix, body, span), ("R.\n</think>\n\n", "R.", (0, 2)))


class Split(unittest.TestCase):
    def test_vllm_qwen3_rules(self) -> None:
        self.assertEqual(regen.split_continuation("x.\n</think>\n\n<tool_call>y"), ("x.\n", "\n\n<tool_call>y", True))
        self.assertEqual(regen.split_continuation("</think>"), ("", None, True))
        self.assertEqual(regen.split_continuation("x <tool_call>y"), ("x ", "<tool_call>y", True))
        self.assertEqual(regen.split_continuation("<tool_call>y"), (None, "<tool_call>y", True))
        self.assertEqual(regen.split_continuation("x"), ("x", None, False))


class Calls(unittest.TestCase):
    def test_check_calls(self) -> None:
        ok = [{"name": "Bash", "arguments": '{"command": "ls"}'}, {"name": "TodoRead", "arguments": "{}"}]
        self.assertIsNone(regen.check_calls(ok, TOOLS))
        for calls, msg in [([{"name": "Exec", "arguments": "{}"}], "unknown tool"),
                           ([{"name": "Bash", "arguments": ""}], "no arguments"),
                           ([{"name": "Bash", "arguments": '{"timeout": }'}], "not JSON"),
                           ([{"name": "Bash", "arguments": "[1]"}], "not an object"),
                           ([{"name": "Bash", "arguments": '{"timeout": 5}'}], "required")]:
            with self.subTest(msg):
                self.assertIn(msg, regen.check_calls(calls, TOOLS))

    def test_vllm_id_format(self) -> None:
        ids = {regen.vllm_random_uuid() for _ in range(200)}
        self.assertEqual(len(ids), 200)
        self.assertTrue(all(len(i) == 16 and int(i, 16) >= 0 for i in ids))


class Verdicts(unittest.TestCase):
    def test_parse(self) -> None:
        good = parse_verdict('```json\n{"stuck": true, "level": "L2", "cut_after": "x", "reflection": " Let me check. ",'
                             ' "reason": "recall"}\n```', 1500)
        self.assertEqual((good.stuck, good.level, good.reflection, good.error), (True, "L2", "Let me check.", None))
        self.assertFalse(parse_verdict('{"stuck": false}', 1500).error)
        for reply, err in [("no json here", "no JSON"), ('{"stuck": true, "level": "L2"}', "empty reflection"),
                           ('{"stuck": true, "level": "L2", "reflection": "' + "x" * 20 + '"}', "longer"),
                           ('{"stuck": true, "level": "L2", "reflection": "a <tool_call> b"}', "markup"),
                           ('{"stuck": true, "level": "L2", "reflection": "a <|im_end|>"}', "markup")]:
            with self.subTest(err):
                verdict = parse_verdict(reply, 10 if err == "longer" else 1500)
                self.assertFalse(verdict.stuck)
                self.assertIn(err, verdict.error)

    def test_markup_in_cut_after_is_dropped(self) -> None:
        verdict = parse_verdict('{"stuck": true, "level": "L1", "cut_after": "</think>", "reflection": "R."}', 1500)
        self.assertEqual((verdict.stuck, verdict.cut_after), (True, None))

    def test_prompt_slots(self) -> None:
        p = build_prompt("A {view} B {thinking} C {action}", "V", "", "ACT")
        self.assertEqual(p, "A V B (empty) C ACT")

    def test_intervene_is_the_trigger(self) -> None:
        # intervene true + level + reflection -> nudge
        a = parse_verdict('{"intervene":true,"level":"L2","reflection":"Try the other path."}', 1500)
        self.assertTrue(a.stuck)
        # intervene false -> no nudge, no error
        b = parse_verdict('{"intervene":false,"reason":"fine"}', 1500)
        self.assertEqual((b.stuck, b.error), (False, None))
        # intervene present but not a boolean -> error (counts toward the breaker), no nudge
        c = parse_verdict('{"intervene":"yes"}', 1500)
        self.assertFalse(c.stuck)
        self.assertTrue(c.error)
        # the strings "true" / "false" and the older "stuck" key are read
        d = parse_verdict('{"intervene":"true","level":"L1","reflection":"Not this way."}', 1500)
        self.assertTrue(d.stuck)
        f = parse_verdict('{"stuck":true,"level":"L1","reflection":"Not this way."}', 1500)
        self.assertTrue(f.stuck)
        g = parse_verdict('{"intervene":"false","reason":"fine"}', 1500)
        self.assertEqual((g.stuck, g.error), (False, None))

    def test_missing_intervene_is_inferred_from_the_reflection(self) -> None:
        # a reflection and a level, no intervene -> a nudge, with a note
        a = parse_verdict('{"level":"L2","cut_after":null,'
                          '"reflection":"This will not reach it; I should check the caller first.","reason":"r"}', 1500)
        self.assertEqual((a.stuck, a.error, a.level), (True, None, "L2"))
        self.assertIn("intervene missing", a.note or "")
        # no intervene and no reflection -> no nudge, no error
        b = parse_verdict('{"reason":"nothing to do"}', 1500)
        self.assertEqual((b.stuck, b.error), (False, None))
        # a reflection but no level still fails the level check
        c = parse_verdict('{"reflection":"do that thing"}', 1500)
        self.assertFalse(c.stuck)
        self.assertTrue((c.error or "").startswith("invalid verdict"))

    def test_json_extraction_tolerates_a_wrapper(self) -> None:
        # prose + a fenced object + a trailing brace: the verdict object is still found
        txt = 'Sure, here is my review.\n```json\n{"intervene":false,"reason":"ok {}"}\n```\nthanks}'
        verdict = parse_verdict(txt, 1500)
        self.assertEqual((verdict.stuck, verdict.error), (False, None))


class RegenApi(unittest.IsolatedAsyncioTestCase):
    """regenerate_api re-generates the whole turn via a plain /v1/messages gateway, injecting the
    reflection as a transient guidance message, keeping the held turn's id and not mutating the student's body."""

    async def _serve(self, handler):
        import aiohttp  # noqa: F401
        from aiohttp import web
        app = web.Application()
        app.router.add_post("/v1/messages", handler)
        runner = web.AppRunner(app, access_log=None)
        await runner.setup()
        site = web.TCPSite(runner, "127.0.0.1", 0)
        await site.start()
        return runner, f"http://127.0.0.1:{site._server.sockets[0].getsockname()[1]}"

    async def test_injects_guidance_keeps_id_and_passes_through_the_turn(self) -> None:
        import json as _json

        import aiohttp
        from aiohttp import web
        seen = {}

        async def handler(request):
            seen["body"] = await request.json()
            seen["auth"] = request.headers.get("Authorization")
            return web.json_response({"id": "gw1", "model": "qwen3.8-27b", "role": "assistant", "type": "message",
                                      "content": [{"type": "thinking", "thinking": "reconsidering"},
                                                  {"type": "text", "text": "ok"},
                                                  {"type": "tool_use", "id": "tu1", "name": "Bash",
                                                   "input": {"command": "ls"}}],
                                      "stop_reason": "tool_use", "usage": {"input_tokens": 10, "output_tokens": 5}})

        runner, url = await self._serve(handler)
        try:
            body = {"model": "qwen3.8-27b", "max_tokens": 1000, "messages": [{"role": "user", "content": "do it"}],
                    "system": "you are an agent", "tools": [{"name": "Bash"}]}
            before = _json.dumps(body)
            held = {"id": "held-id", "model": "qwen3.8-27b",
                    "content": [{"type": "tool_use", "id": "x", "name": "Bash", "input": {}}]}
            async with aiohttp.ClientSession() as s:
                res = await regen.regenerate_api(s, url, {"Authorization": "Bearer k"}, body, held,
                                                 v("I should check the caller first."))
            self.assertTrue(res.ok, res.reason)
            self.assertEqual(res.message["id"], "held-id")                      # held id kept
            self.assertEqual([b["type"] for b in res.message["content"]], ["thinking", "text", "tool_use"])
            self.assertEqual(seen["auth"], "Bearer k")                          # upstream auth forwarded
            last = seen["body"]["messages"][-1]
            self.assertEqual(last["role"], "user")                             # guidance is a trailing user message
            self.assertIn("I should check the caller first.", last["content"])
            self.assertEqual(seen["body"]["system"], "you are an agent")       # system + tools carried over
            self.assertTrue(seen["body"]["tools"])
            self.assertEqual(_json.dumps(body), before)                         # the student's own body is not mutated
        finally:
            await runner.cleanup()

    async def test_rejects_a_dropped_tool_call(self) -> None:
        import aiohttp
        from aiohttp import web

        async def handler(request):
            await request.json()
            return web.json_response({"id": "gw2", "content": [{"type": "text", "text": "I am done"}],
                                      "stop_reason": "end_turn", "usage": {}})

        runner, url = await self._serve(handler)
        try:
            held = {"id": "h", "content": [{"type": "tool_use", "id": "x", "name": "Bash", "input": {}}]}
            async with aiohttp.ClientSession() as s:
                res = await regen.regenerate_api(s, url, {}, {"model": "m", "messages": []}, held, v("x."))
            self.assertFalse(res.ok)
            self.assertIn("regenerated turn has none", res.reason or "")
        finally:
            await runner.cleanup()


if __name__ == "__main__":
    unittest.main()
