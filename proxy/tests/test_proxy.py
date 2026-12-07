"""End-to-end tests: an agent client -> the proxy -> a vLLM-like stub upstream, with a stub teacher.
Synthetic content only; no model, GPU or network beyond 127.0.0.1.
Run: cd proxy && CUDA_VISIBLE_DEVICES="" python -m unittest -v tests.test_proxy
"""
from __future__ import annotations

import asyncio
import json
import os
import re
import tempfile
import time
import unittest

import aiohttp

from teacher_proxy.config import Listener, ProxyConfig, TeacherConfig
from teacher_proxy.server import Proxy
from teacher_proxy.sse import KEEPALIVE, EventSplitter, MessageAccumulator
from teacher_proxy.teacher import parse_verdict
from tests.stubs import (THINKING, TeacherStub, Upstream, raw_status, request_body, serve, stuck, turn_message,
                         vllm_like_stream)

REFLECTION = ("Hmm, the same linker error three times. The flags are not the problem; "
              "I should look at which library defines the missing symbol.")
CONTINUATION = ("Let me find which library defines the symbol.\n</think>\n\n<tool_call>\n<function=Bash>\n"
                "<parameter=command>\nnm -D /usr/lib/libfoo.so | grep bar_init\n</parameter>\n</function>\n</tool_call>")


def parse(data: bytes) -> tuple[dict, list]:
    sp, acc = EventSplitter(), MessageAccumulator()
    events = [e for e in sp.feed(data) if e.data is not None]
    for e in events:
        acc.feed(e.data)
    return acc.message(), events


class ProxyCase(unittest.IsolatedAsyncioTestCase):
    mode, review_every, regen, keepalive_s, teacher_timeout, teacher_api = "on", 1, "continue", 0.05, 5.0, "anthropic"
    hold_deadline_s, review_reserve_s, auth, breaker_failures = 30.0, 10.0, None, 5
    teacher_view, teacher_transcript_max_chars = "compact", 10000
    teacher_retries, teacher_retry_backoff_s = 3, 0.01
    record_samples = False

    async def asyncSetUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.up, self.teacher = Upstream(), TeacherStub()
        self.up_runner, self.up_url = await serve(self.up.app())
        self.t_runner, self.t_url = await serve(self.teacher.app())
        self.cfg = ProxyConfig(listeners=[Listener("127.0.0.1", 0, self.up_url)], log_dir=self.tmp.name,
                               mode=self.mode, review_every=self.review_every, regen=self.regen,
                               keepalive_s=self.keepalive_s, hold_deadline_s=self.hold_deadline_s,
                               review_reserve_s=self.review_reserve_s, auth=self.auth,
                               record_samples=self.record_samples,
                               teacher=TeacherConfig(url=self.t_url, model="teacher-model", key="k-teacher",
                                                     api=self.teacher_api, timeout_s=self.teacher_timeout,
                                                     breaker_failures=self.breaker_failures, view=self.teacher_view,
                                                     transcript_max_chars=self.teacher_transcript_max_chars,
                                                     retries=self.teacher_retries,
                                                     retry_backoff_s=self.teacher_retry_backoff_s))
        self.proxy = Proxy(self.cfg)
        await self.proxy.start()
        self.p_runner, self.p_url = await serve(self.proxy.app(self.cfg.listeners[0]))
        self.client = aiohttp.ClientSession()

    async def asyncTearDown(self) -> None:
        await self.client.close()
        for r in (self.p_runner, self.t_runner, self.up_runner):
            await r.cleanup()
        await self.proxy.stop()
        self.tmp.cleanup()

    async def post(self, body: dict, trial: str = "trial-a", headers: dict | None = None, path: str | None = None,
                   timeout: float | None = None) -> tuple[int, bytes, dict]:
        h = {"Content-Type": "application/json", "x-api-key": "sess-123", "Authorization": "Bearer sess-123",
             "anthropic-version": "2023-06-01", **(headers or {})}
        url = self.p_url + (path if path is not None else f"/t/{trial}/v1/messages")
        async with self.client.post(url, data=json.dumps(body).encode(), headers=h,
                                    timeout=aiohttp.ClientTimeout(total=timeout)) as r:
            return r.status, await r.read(), dict(r.headers)

    def log(self, name: str) -> list[dict]:
        with open(f"{self.tmp.name}/{name}.jsonl") as f:
            return [json.loads(line) for line in f]

    def original(self, msg: dict | None = None, complete: bool = True) -> bytes:
        return vllm_like_stream(msg or self.up.message, complete=complete)


class PassThrough(ProxyCase):
    review_every = 1000

    async def test_bytes_identical_both_ways(self) -> None:
        body = request_body(3)
        status, data, _ = await self.post(body)
        self.assertEqual(status, 200)
        self.assertEqual(data, self.original())                       # response: byte for byte
        sent = self.up.requests[-1]
        self.assertEqual(sent["path"], "/v1/messages")                # /t/<trial> stripped
        self.assertEqual(sent["raw"], json.dumps(body).encode())       # request: byte for byte
        self.assertEqual(sent["headers"]["x-api-key"], "sess-123")
        self.assertEqual(sent["headers"]["Authorization"], "Bearer sess-123")
        self.assertEqual(self.teacher.calls, [])
        self.assertEqual(self.log("calls")[-1]["kind"], "main")

    async def test_allowed_routes_only(self) -> None:
        async with self.client.get(f"{self.p_url}/t/x/v1/models") as r:
            self.assertEqual((await r.json())["data"][0]["id"], "qwen3.8-27b")
        async with self.client.get(f"{self.p_url}/health") as r:
            self.assertEqual(r.status, 200)
        for method, path in [("GET", "/v1/models"), ("POST", "/v1/messages"), ("POST", "/invocations"),
                             ("POST", "/t/x/v1/completions"), ("POST", "/t/x/v1/./messages"), ("POST", "/t/a%20b/v1/messages"),
                             ("POST", "/t/x/../../invocations"), ("POST", "/t/x//v1/messages"), ("DELETE", "/t/x/v1/messages"),
                             ("POST", "/t/" + "x" * 129 + "/v1/messages"), ("GET", "/t/x/metrics")]:
            self.assertIn(await raw_status(self.p_url, method, path), (404, 405), (method, path))
        self.assertEqual(self.up.paths(), ["/v1/models", "/health"])
        unknown = [c for c in self.log("calls") if c["kind"] == "unknown-path"]
        self.assertIn("/invocations", [c["path"] for c in unknown])


class SkipKinds(ProxyCase):
    async def test_subagent_utility_and_non_stream_are_not_reviewed(self) -> None:
        self.teacher.reply = stuck()
        for headers, body, kind in [({"x-claude-code-agent-id": "a1"}, request_body(4), "sub"),
                                    ({}, request_body(4, tools=False), "utility")]:
            status, data, _ = await self.post(body, headers=headers)
            self.assertEqual((status, data), (200, self.original()))
            self.assertEqual(self.log("calls")[-1]["kind"], kind)
            self.assertIsNone(self.log("calls")[-1]["turn"])
        status, data, _ = await self.post(request_body(4, stream=False))           # counted, never held
        self.assertEqual(data, self.original())
        self.assertEqual(self.teacher.calls, [])


class SampleRecording(ProxyCase):
    """record_samples: every main / sub-agent model call is written to samples.jsonl as (request, delivered reply)."""
    record_samples, review_every = True, 1000

    async def test_passthrough_main_and_sub_calls_are_recorded(self) -> None:
        body = request_body(3)
        status, data, _ = await self.post(body)
        self.assertEqual(status, 200)
        await self.post(request_body(4), headers={"x-claude-code-agent-id": "a1"})
        await self.post(request_body(4, tools=False))                  # utility call: not a training sample
        recs = self.log("samples")
        self.assertEqual([r["kind"] for r in recs], ["main", "sub"])
        self.assertEqual(recs[0]["request"], body)
        msg, _ = parse(self.original())
        self.assertEqual(recs[0]["response"], msg)
        self.assertEqual((recs[0]["delivered"], recs[0]["reflection_span"]), ("original", None))

    async def test_upstream_errors_are_not_recorded(self) -> None:
        self.up.status = 500
        await self.post(request_body(3))
        self.assertEqual(self.log("samples"), [])


class SampleRecordingRegenerated(ProxyCase):
    record_samples, review_every = True, 1

    async def test_regenerated_turn_is_recorded_with_the_reflection_span(self) -> None:
        self.teacher.reply = stuck(REFLECTION)
        self.up.completion_text = CONTINUATION
        status, data, _ = await self.post(request_body(5))
        self.assertEqual(status, 200)
        rec = self.log("samples")[-1]
        msg, _ = parse(data)
        self.assertEqual((rec["kind"], rec["delivered"]), ("main", "regenerated"))
        self.assertEqual(rec["response"], msg)
        a, b = rec["reflection_span"]
        self.assertEqual(rec["response"]["content"][0]["thinking"][a:b], REFLECTION)

    async def test_original_held_turn_is_recorded_without_a_span(self) -> None:
        await self.post(request_body(5))                              # the teacher stub's default: not stuck
        rec = self.log("samples")[-1]
        self.assertEqual((rec["delivered"], rec["reflection_span"]), ("original", None))


class SamplesOffByDefault(ProxyCase):
    review_every = 1000

    async def test_no_samples_file(self) -> None:
        await self.post(request_body(3))
        self.assertFalse(os.path.exists(f"{self.tmp.name}/samples.jsonl"))


class TurnCounting(ProxyCase):
    mode, review_every = "dry", 3

    async def test_reviews_every_n_main_turns_and_retries_reuse_the_index(self) -> None:
        for n in [0, 1, 1, 2, 2, 3, 4, 5]:          # turns 1, 2, 2 (retry), 3 (review), 3 (retry), 4, 5, 6 (review)
            status, data, _ = await self.post(request_body(n))
            self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
        main = [c for c in self.log("calls") if c["kind"] == "main"]
        self.assertEqual([c["turn"] for c in main], [1, 2, 2, 3, 3, 4, 5, 6])
        self.assertEqual([c["turn"] for c in main if c.get("reviewed")], [3, 6])
        self.assertEqual(len(self.teacher.calls), 2)

    async def test_trials_are_counted_separately(self) -> None:
        for trial in ["t1", "t2"]:
            for n in range(3):
                await self.post(request_body(n), trial=trial)
        self.assertEqual(sorted(r["trial"] for r in self.log("reviews")), ["t1", "t2"])


class DryMode(ProxyCase):
    mode = "dry"

    async def test_stuck_verdict_is_logged_but_original_released(self) -> None:
        self.teacher.reply = stuck()
        status, data, _ = await self.post(request_body(5))
        self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
        self.assertNotIn("/v1/completions", self.up.paths())
        rec = self.log("reviews")[-1]
        self.assertTrue(rec["verdict"]["stuck"])
        self.assertEqual(rec["delivered"], "original")
        self.assertEqual(rec["held"]["content"][0]["thinking"], THINKING)


class Regenerate(ProxyCase):
    async def test_not_stuck_releases_original(self) -> None:
        status, data, _ = await self.post(request_body(5))
        self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
        self.assertNotIn("/v1/completions", self.up.paths())

    async def test_teacher_gets_view_and_its_own_key_only(self) -> None:
        await self.post(request_body(5))
        call = self.teacher.calls[-1]
        prompt = call["json"]["messages"][0]["content"]
        self.assertIn("Reproduce the bug described in /app/README.", prompt)
        self.assertIn("make -j8 2>&1 | tail -5", prompt)             # the held turn's proposed action
        self.assertIn("I'll rebuild with the same flags", prompt)     # the held turn's thinking
        self.assertEqual(call["json"]["model"], "teacher-model")
        self.assertEqual(call["headers"]["x-api-key"], "k-teacher")
        self.assertNotIn("sess-123", json.dumps(call["headers"]))

    async def test_stuck_turn_is_regenerated_by_the_student(self) -> None:
        self.teacher.reply, self.teacher.delay = stuck(REFLECTION), 0.3
        self.up.completion_text = CONTINUATION
        status, data, _ = await self.post(request_body(5))
        self.assertEqual(status, 200)
        self.assertGreaterEqual(data.count(KEEPALIVE), 3)              # agent kept alive during the hold
        msg, events = parse(data)
        self.assertEqual([e.name for e in events].count("message_start"), 1)
        self.assertTrue(data.startswith(self.original()[:data.index(b"\n\n") + 2]))   # upstream's own message_start
        self.assertEqual(msg["id"], self.up.message["id"])
        self.assertEqual([b["type"] for b in msg["content"]], ["thinking", "text", "tool_use"])
        expect = THINKING.rstrip() + "\n\n" + REFLECTION + "\n\nLet me find which library defines the symbol.\n"
        self.assertEqual(msg["content"][0]["thinking"], expect)
        self.assertRegex(msg["content"][0]["signature"], r"^[0-9a-f]{32}$")
        self.assertEqual(msg["content"][1]["text"], "\n\n")
        tool = msg["content"][2]
        self.assertEqual((tool["name"], tool["input"]), ("Bash", {"command": "nm -D /usr/lib/libfoo.so | grep bar_init"}))
        self.assertRegex(tool["id"], r"^chatcmpl-tool-[0-9a-f]{16}$")
        self.assertEqual(msg["stop_reason"], "tool_use")
        # the continuation was asked for with the student's own prompt + its kept thinking + the reflection
        comp = [r for r in self.up.requests if r["path"] == "/v1/completions"][-1]["json"]
        prefix = THINKING.rstrip() + "\n\n" + REFLECTION + "\n\n"
        self.assertEqual(comp["prompt"], list(range(1, 1201)) + [100000 + ord(c) for c in prefix])
        self.assertEqual((comp["temperature"], comp["max_tokens"], comp["stream"]), (1.0, 32000 - len(prefix), False))
        render = [r for r in self.up.requests if r["path"] == "/v1/chat/completions/render"][-1]
        self.assertTrue(render["json"]["add_generation_prompt"])
        self.assertEqual(render["headers"]["x-api-key"], "sess-123")
        rec = self.log("reviews")[-1]
        self.assertEqual(rec["delivered"], "regenerated")
        self.assertFalse(rec["regen"]["implicit_close"])
        a, b = rec["regen"]["span"]
        self.assertEqual(msg["content"][0]["thinking"][a:b], REFLECTION)

    async def test_cut_after_drops_the_rest_of_the_thinking(self) -> None:
        self.teacher.reply = stuck(REFLECTION, cut_after="linker error.")
        self.up.completion_text = CONTINUATION
        status, data, _ = await self.post(request_body(5))
        msg, _ = parse(data)
        self.assertEqual(msg["content"][0]["thinking"],
                         "The build failed again with the same linker error.\n\n" + REFLECTION
                         + "\n\nLet me find which library defines the symbol.\n")
        self.assertTrue(self.log("reviews")[-1]["regen"]["cut_applied"])

    async def test_bad_regenerations_release_the_original(self) -> None:
        call = ("<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>")
        cases = [
            ("no_close", {"completion_text": "still thinking about the flags"}, "not closed"),
            # no </think>: delivered only as "reasoning, then complete parsable calls and nothing else"
            ("implicit_text_after_call", {"completion_text": "still thinking " + call + " then more"}, "after the tool calls"),
            ("implicit_cut_off_call", {"completion_text": "still thinking <tool_call>\n<function=Bash>"}, "unfinished"),
            ("implicit_markup_before_call", {"completion_text": "still <|im_end|> thinking " + call}, "inside the thinking"),
            ("implicit_unparsable_call", {"completion_text": "still thinking <tool_call>\nnot a call\n</tool_call>"},
             "no tool call could be parsed"),
            ("implicit_unknown_tool", {"completion_text": "still thinking " + call.replace("Bash", "Exec")}, "unknown tool"),
            ("length", {"completion_text": CONTINUATION, "finish_reason": "length"}, "max_tokens"),
            ("unknown_tool", {"completion_text": "ok\n</think>\n\n" + call.replace("Bash", "Exec")}, "unknown tool"),
            ("missing_required", {"completion_text": "ok\n</think>\n\n<tool_call>\n<function=Bash>\n<parameter=timeout>\n5\n"
                                                     "</parameter>\n</function>\n</tool_call>"}, "required"),
            ("cut_off_call", {"completion_text": "ok\n</think>\n\n<tool_call>\n<function=Bash>"}, "unfinished"),
            ("no_call", {"completion_text": "ok\n</think>\n\nI give up."}, "has none"),
            ("call_in_thinking", {"completion_text": "ok " + call + " more\n</think>\n\n" + call}, "inside the thinking"),
            ("render_mismatch", {"completion_text": CONTINUATION, "render_len": 999}, "the student's had 1200"),
        ]
        self.teacher.reply = stuck(REFLECTION)
        for i, (name, setup, reason) in enumerate(cases):
            with self.subTest(name):
                self.up.completion_text, self.up.finish_reason, self.up.render_len = "", "stop", None
                for k, v in setup.items():
                    setattr(self.up, k, v)
                status, data, _ = await self.post(request_body(5), trial=f"bad-{i}")
                self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
                rec = self.log("reviews")[-1]
                self.assertEqual((rec["trial"], rec["delivered"]), (f"bad-{i}", "original"))
                self.assertIn(reason, rec["regen"]["reason"])

    async def test_missing_think_close_before_a_tool_call(self) -> None:
        # the student skipped </think> and went straight to complete calls: built as a real turn would be
        call = ("<tool_call>\n<function=Bash>\n<parameter=command>\nnm -D /usr/lib/libfoo.so | grep bar_init\n"
                "</parameter>\n</function>\n</tool_call>")
        self.teacher.reply = stuck(REFLECTION)
        for i, (lead, tail) in enumerate([("", ""), ("Let me find which library defines the symbol.\n\n",
                                                     "\n\nLet me find which library defines the symbol.")]):
            with self.subTest(lead=lead):
                self.up.completion_text = lead + call
                status, data, _ = await self.post(request_body(5), trial=f"implicit-{i}")
                msg, _ = parse(data)
                self.assertEqual([b["type"] for b in msg["content"]], ["thinking", "text", "tool_use"])
                self.assertEqual(msg["content"][0]["thinking"], THINKING.rstrip() + "\n\n" + REFLECTION + tail + "\n")
                self.assertEqual(msg["content"][1]["text"], "\n\n")
                self.assertEqual(msg["content"][2]["input"], {"command": "nm -D /usr/lib/libfoo.so | grep bar_init"})
                rec = self.log("reviews")[-1]
                self.assertEqual((rec["trial"], rec["delivered"]), (f"implicit-{i}", "regenerated"))
                self.assertTrue(rec["regen"]["implicit_close"])
                a, b = rec["regen"]["span"]
                self.assertEqual(msg["content"][0]["thinking"][a:b], REFLECTION)

    async def test_tool_choice_any_is_not_regenerated(self) -> None:
        self.teacher.reply, self.up.completion_text = stuck(REFLECTION), CONTINUATION
        status, data, _ = await self.post(request_body(5, tool_choice={"type": "any"}))
        self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
        self.assertIn("tool_choice", self.log("reviews")[-1]["regen"]["reason"])
        self.assertNotIn("/v1/completions", self.up.paths())


class TeacherFailures(ProxyCase):
    teacher_timeout = 0.5

    async def test_teacher_failures_release_the_original(self) -> None:
        cases = [("http_500", {"status": 500}, "HTTP 500"),
                 ("not_json", {"reply": "I think the agent is stuck."}, "no JSON"),
                 ("bad_level", {"reply": json.dumps({"stuck": True, "level": "L7", "reflection": "x"})}, "level"),
                 ("markup", {"reply": stuck("Wait.</think><tool_call>")}, "markup"),
                 ("timeout", {"delay": 1.0}, "Timeout")]
        for i, (name, setup, err) in enumerate(cases):
            with self.subTest(name):
                self.teacher.status, self.teacher.delay, self.teacher.reply = 200, 0.0, stuck(REFLECTION)
                for k, v in setup.items():
                    setattr(self.teacher, k, v)
                self.up.completion_text = CONTINUATION
                status, data, _ = await self.post(request_body(5), trial=f"tf-{i}")
                self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
                rec = self.log("reviews")[-1]
                self.assertEqual(rec["delivered"], "original")
                self.assertFalse(rec["verdict"]["stuck"])
                self.assertIn(err, rec["verdict"]["error"])
        self.assertNotIn("/v1/completions", self.up.paths())


class TeacherRetries(ProxyCase):
    """Fast, transient teacher failures (gateway "no service available", 429, 502-504) are retried within
    the review's deadline; other failures still fail open at once."""

    async def test_transient_failures_are_retried_until_the_teacher_answers(self) -> None:
        for i, (status, text) in enumerate([(400, '{"error":{"message":"no service available for rule r"}}'),
                                            (429, "rate limited"), (503, "busy")]):
            with self.subTest(status):
                self.teacher.calls.clear()
                self.teacher.fail_first, self.teacher.fail_status, self.teacher.fail_text = 2, status, text
                self.teacher.reply, self.up.completion_text = stuck(REFLECTION), CONTINUATION
                await self.post(request_body(5), trial=f"tr-{i}")
                rec = self.log("reviews")[-1]
                self.assertEqual(len(self.teacher.calls), 3)
                self.assertEqual(rec["delivered"], "regenerated")
                self.assertEqual(rec["verdict"]["call"]["attempts"], 3)

    async def test_retries_are_bounded_then_fail_open(self) -> None:
        self.teacher.fail_first = 99                                   # the gateway never recovers
        await self.post(request_body(5))
        rec = self.log("reviews")[-1]
        self.assertEqual(len(self.teacher.calls), 1 + self.teacher_retries)
        self.assertEqual(rec["delivered"], "original")
        self.assertIn("after 4 tries", rec["verdict"]["error"])

    async def test_other_failures_are_not_retried(self) -> None:
        for i, (status, text) in enumerate([(400, "bad request: max_tokens"), (401, "unauthorized"),
                                            (500, "transform 'rule_thinking' failed")]):
            with self.subTest(status):
                self.teacher.calls.clear()
                self.teacher.fail_first, self.teacher.fail_status, self.teacher.fail_text = 99, status, text
                await self.post(request_body(5), trial=f"nr-{i}")
                self.assertEqual(len(self.teacher.calls), 1)
                self.assertEqual(self.log("reviews")[-1]["delivered"], "original")


class NoTeacherRetries(ProxyCase):
    teacher_retries = 0

    async def test_zero_retries_is_the_old_behaviour(self) -> None:
        self.teacher.fail_first = 99
        await self.post(request_body(5))
        self.assertEqual(len(self.teacher.calls), 1)
        self.assertNotIn("tries", self.log("reviews")[-1]["verdict"]["error"])


class Slots(ProxyCase):
    review_every = 2

    async def test_no_tool_turn_is_reviewed(self) -> None:
        # a due turn with no tool call is the student about to stop — it is reviewed, not skipped
        self.up.messages = [turn_message(1), turn_message(2, tool=False), turn_message(3)]
        for n in range(3):                                     # turn 2 is due and has no tool call
            await self.post(request_body(n))
        recs = self.log("reviews")
        self.assertEqual([(r["turn"], r.get("skipped")) for r in recs], [(2, None)])
        self.assertEqual(len(self.teacher.calls), 1)

    async def test_upstream_error_is_relayed_and_gives_the_slot_back(self) -> None:
        await self.post(request_body(0))
        self.up.status = 429
        status, data, _ = await self.post(request_body(1))                         # turn 2, due
        self.assertEqual((status, data), (429, self.up.error_body))
        self.up.status = 200
        await self.post(request_body(1))                                           # retry of turn 2: reviewed now
        recs = self.log("reviews")
        self.assertEqual([(r["turn"], r.get("skipped", "")[:21]) for r in recs],
                         [(2, "upstream answered 429"), (2, "")])
        self.assertEqual(len(self.teacher.calls), 1)

    async def test_busy_teacher_is_waited_for(self) -> None:
        # no concurrency cap on reviews — when a slot is taken, a review waits for it instead of being skipped
        self.proxy.teacher.sem = asyncio.Semaphore(1)                    # one teacher slot, held by trial-a's review
        self.teacher.delay = 0.5
        await self.post(request_body(0), trial="trial-a")
        await self.post(request_body(0), trial="trial-b")
        a = asyncio.create_task(self.post(request_body(1), trial="trial-a"))      # turn 2, due: takes the slot
        await asyncio.sleep(0.2)
        status, data, _ = await self.post(request_body(1), trial="trial-b")       # turn 2, due: waits, then reviewed
        await a
        self.assertEqual(status, 200)
        recs = [(r["trial"], r["turn"], r.get("skipped")) for r in self.log("reviews")]
        self.assertIn(("trial-b", 2, None), recs)                                 # reviewed, not skipped
        self.assertNotIn("teacher busy", [r.get("skipped") for r in self.log("reviews")])
        self.assertEqual(len(self.teacher.calls), 2)

    async def test_failed_teacher_still_uses_the_slot(self) -> None:
        self.teacher.status = 500
        for n in range(4):
            await self.post(request_body(n))
        self.assertEqual(len(self.teacher.calls), 2)                             # turns 2 and 4, not 2, 3, 4


class StreamProblems(ProxyCase):
    async def test_incomplete_upstream_stream_is_passed_on_unchanged(self) -> None:
        self.up.complete = False
        status, data, _ = await self.post(request_body(5))
        self.assertEqual(data.replace(KEEPALIVE, b""), self.original(complete=False))
        self.assertEqual(self.log("reviews")[-1]["skipped"], "upstream stream error, incomplete, or unparsable")
        self.assertEqual(self.teacher.calls, [])

    async def test_agent_disconnect_during_hold(self) -> None:
        self.teacher.delay = 1.0
        with self.assertRaises(asyncio.TimeoutError):
            await self.post(request_body(5), timeout=0.4)
        await asyncio.sleep(0.3)
        self.assertEqual(self.log("reviews")[-1]["delivered"], "none: agent disconnected")
        self.teacher.delay = 0.0
        status, data, _ = await self.post(request_body(6))                        # the proxy still serves
        self.assertEqual(data.replace(KEEPALIVE, b""), self.original())

    async def test_slow_first_event_gets_keepalives(self) -> None:
        self.up.first_event_delay = 0.3
        t0 = time.monotonic()
        async with self.client.post(f"{self.p_url}/t/x/v1/messages", data=json.dumps(request_body(5)).encode(),
                                    headers={"Content-Type": "application/json"}) as r:
            first = await r.content.readany()
            gap = time.monotonic() - t0
            rest = first + await r.read()
        self.assertEqual(first[:len(KEEPALIVE)], KEEPALIVE)
        self.assertLess(gap, 0.25)
        self.assertEqual(rest.replace(KEEPALIVE, b""), self.original())


class CloseThink(ProxyCase):
    regen = "close_think"

    async def test_close_think_mode(self) -> None:
        self.teacher.reply = stuck(REFLECTION)
        self.up.completion_text = ("<tool_call>\n<function=Read>\n<parameter=file_path>\n/usr/include/foo.h\n"
                                   "</parameter>\n</function>\n</tool_call>")
        status, data, _ = await self.post(request_body(5))
        msg, _ = parse(data)
        self.assertEqual(msg["content"][0]["thinking"], THINKING.rstrip() + "\n\n" + REFLECTION + "\n")
        self.assertEqual(msg["content"][1], {"type": "text", "text": "\n\n"})
        self.assertEqual(msg["content"][2]["input"], {"file_path": "/usr/include/foo.h"})
        comp = [r for r in self.up.requests if r["path"] == "/v1/completions"][-1]["json"]
        tail = "".join(chr(t - 100000) for t in comp["prompt"][1200:])
        self.assertTrue(tail.endswith(REFLECTION + "\n</think>\n\n"))


class OpenAITeacher(ProxyCase):
    teacher_api = "openai"

    async def test_openai_dialect(self) -> None:
        self.teacher.reply, self.up.completion_text = stuck(REFLECTION), CONTINUATION
        status, data, _ = await self.post(request_body(5))
        self.assertEqual(self.log("reviews")[-1]["delivered"], "regenerated")
        self.assertEqual(self.teacher.calls[-1]["headers"]["Authorization"], "Bearer k-teacher")


class Logs(ProxyCase):
    async def test_log_lines_are_json_with_timestamps(self) -> None:
        self.teacher.reply, self.up.completion_text = stuck(REFLECTION), CONTINUATION
        await self.post(request_body(5))
        for name in ("calls", "reviews"):
            for rec in self.log(name):
                self.assertRegex(rec["ts"], r"^\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d$")


class FullView(ProxyCase):
    """The teacher reads the whole run (reconstructed across compactions) as a conversation. It keeps no notes."""
    mode, teacher_view, review_every = "dry", "full", 1

    def _reply(self, intervene: bool = False, level=None, reflection=None, reason: str = "r") -> str:
        return json.dumps({"intervene": intervene, "level": level, "cut_after": None,
                           "reflection": reflection, "reason": reason})

    async def test_whole_run_is_a_conversation_and_survives_compaction(self) -> None:
        self.teacher.replies = [self._reply(), self._reply()]
        # review 1: the student's context holds 6 turns (ids 0..5)
        await self.post(request_body(6))
        # the reviewer instructions are the system prompt; the run is a conversation, not one blob
        self.assertIn("AS A CONVERSATION", self.teacher.system(0))
        convo1 = self.teacher.convo(0)
        roles = [m["role"] for m in convo1]
        self.assertEqual(roles.count("assistant"), 6)                  # one assistant message per student turn: structure kept
        # the student's own system prompt and tool list are shown before the run (Q1 fix)
        self.assertIn("THE STUDENT'S OWN INSTRUCTIONS", self.teacher.convo_text(0))
        self.assertIn("an agent in a sandbox", self.teacher.convo_text(0))
        self.assertIn("Bash", self.teacher.convo_text(0))
        self.assertEqual(roles[roles.index("assistant") - 1], "user")  # a user message (the task) sits before turn 1
        self.assertIn("(student turn 1)", self.teacher.convo_text(0))
        self.assertNotIn("YOUR NOTES", self.teacher.convo_text(0))     # no notes section anywhere

        # review 2 after a compaction: the student now sees only 2 turns, but the teacher still sees all 6
        await self.post(request_body(2))
        text2 = self.teacher.convo_text(1)
        self.assertIn("context was compacted here", text2)            # compaction marked for the teacher
        self.assertGreaterEqual(text2.count("(student turn "), 6)      # the dropped turns are still there
        self.assertIn("about turn 2", text2)

    async def test_intervene_drives_regeneration(self) -> None:
        # intervene (not an assessment) triggers; an intervening verdict needs a level and a reflection
        v = parse_verdict(self._reply(True, "L2", "This step will not help; let me check the other path."), 1500)
        self.assertTrue(v.stuck)
        self.assertEqual(v.level, "L2")
        v2 = parse_verdict(self._reply(False), 1500)
        self.assertFalse(v2.stuck)
        self.assertIsNone(v2.error)

    async def test_teacher_call_is_measured(self) -> None:
        # the review log keeps what the endpoint reported: thinking length, usage, stop_reason, the call's seconds
        self.teacher.replies = [self._reply()]
        self.teacher.thinking = "t" * 700
        self.teacher.usage = {"input_tokens": 5000, "output_tokens": 900}
        await self.post(request_body(6))
        call = self.log("reviews")[-1]["verdict"]["call"]
        self.assertEqual(call["thinking_chars"], 700)
        self.assertEqual(call["usage"], {"input_tokens": 5000, "output_tokens": 900})
        self.assertEqual(call["stop_reason"], "end_turn")
        self.assertEqual(call["blocks"], ["thinking", "text"])
        self.assertGreaterEqual(call["call_s"], 0)

    async def test_missing_intervene_with_a_reflection_is_a_nudge(self) -> None:
        # a verdict with a valid reflection at L2 must not be dropped when intervene is missing
        self.teacher.replies = ['{"level": "L2", "cut_after": null,'
                                ' "reflection": "This will not reach it; I should check the caller.", "reason": "r"}']
        await self.post(request_body(6))
        v = self.log("reviews")[-1]["verdict"]
        self.assertTrue(v["stuck"])
        self.assertIsNone(v["error"])
        self.assertIn("intervene missing", v["note"])

    async def test_student_messages_are_not_mutated(self) -> None:
        # the proxy must relay the student's request byte for byte; building the teacher's view must not change it
        self.teacher.replies = [self._reply()]
        body = request_body(6)
        before = json.dumps(body)
        status, data, _ = await self.post(body)
        self.assertEqual(status, 200)
        self.assertEqual(self.up.requests[-1]["raw"], before.encode())   # upstream saw the original request unchanged
        self.assertEqual(json.dumps(body), before)                        # our own copy is unchanged too


class CompactionCount(unittest.TestCase):
    """Only a shorter request that drops earlier student turns is a compaction (see TrialState.ingest)."""

    def _count(self, bodies: list) -> int:
        from teacher_proxy.server import TrialState
        st = TrialState()
        for b in bodies:
            st.ingest(b)
        return sum(1 for x in st.archive if x.get("compacted"))

    def test_claude_code_tidying_is_not_a_compaction(self) -> None:
        task = {"role": "user", "content": [{"type": "text", "text": "Reproduce the bug."}]}
        note = {"role": "user", "content": [{"type": "text", "text": "<system-reminder>x</system-reminder>"}]}
        start2, start1 = request_body(0), request_body(0)
        start2["messages"] = [task, note]                       # session start: 2 messages, then 1, no student turn lost
        start1["messages"] = [task]
        self.assertEqual(self._count([start2, start1, request_body(3), request_body(6)]), 0)

    def test_one_real_compaction_counts_once(self) -> None:
        summary = {"role": "user", "content": [{"type": "text", "text": "This session is being continued ..."}]}
        after5, after3 = request_body(0), request_body(0)
        after5["messages"] = [summary, summary, summary, summary, summary]   # right after a compaction: 5 then 3
        after3["messages"] = [summary, summary, summary]
        self.assertEqual(self._count([request_body(6), after5, after3, request_body(1)]), 1)


class TranscriptTrim(unittest.TestCase):
    """view.transcript_messages must keep the frame and the task even when the run is trimmed to fit."""
    def test_frame_and_task_survive_trim(self) -> None:
        from teacher_proxy import view
        archive = []
        for i in range(40):
            archive.append({"role": "assistant", "content": [{"type": "thinking", "thinking": "T" * 400},
                                                              {"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {"command": "x"}}]})
            archive.append({"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": "R" * 400}]})
        msgs = view.transcript_messages("THE-TASK-MARKER", archive, lambda s: s, 3000,
                                        student_system="BIG-SYSTEM " * 400, student_tools=["Bash", "Read"])
        text = "\n".join(b["text"] for m in msgs for b in m["content"])
        self.assertIn("THE STUDENT\'S OWN INSTRUCTIONS", text)   # frame kept
        self.assertIn("THE-TASK-MARKER", text)                     # task kept (the head-budget bug dropped it)
        self.assertIn("left out here for length", text)            # middle was trimmed
        self.assertLess(sum(len(b["text"]) for m in msgs for b in m["content"]), 3000 * 2)

    def test_earlier_nudge_is_marked_inline(self) -> None:
        # a nudge delivered earlier sits inside a turn's thinking; the teacher's view wraps it so the teacher can
        # tell its own words from the student's
        from teacher_proxy import view
        refl = "I should re-read the parser before I go on."
        archive = [{"role": "assistant", "content": [{"type": "thinking", "thinking": "trying things. " + refl},
                                                     {"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "x"}}]},
                   {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": "ok"}]}]
        msgs = view.transcript_messages("TASK", archive, lambda s: s, 100000,
                                        interventions=[{"reflection": refl, "level": "L2"}])
        text = "\n".join(b["text"] for m in msgs for b in m["content"])
        self.assertIn("[earlier nudge L2: " + refl + "]", text)     # marked, not shown as the student's own reasoning



if __name__ == "__main__":
    unittest.main()
