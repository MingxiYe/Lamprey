"""Tests for the robustness / security / fidelity hardening. Synthetic content only;
no model, GPU or network beyond 127.0.0.1.
Run: cd proxy && CUDA_VISIBLE_DEVICES="" python -m unittest -v tests.test_hardening
"""
from __future__ import annotations

import asyncio
import gzip
import json
import os
import stat
import tempfile
import time
import unittest

import aiohttp

from teacher_proxy import config as config_mod
from teacher_proxy.auth import request_token, trial_token
from teacher_proxy.config import AuthConfig
from teacher_proxy.sse import KEEPALIVE
from tests.stubs import request_body, stuck, turn_message
from tests.test_proxy import CONTINUATION, REFLECTION, ProxyCase, parse

CALL_LS = "<tool_call>\n<function=Bash>\n<parameter=command>\nls\n</parameter>\n</function>\n</tool_call>"
SECRET = b"secret-for-tests-only"
UPSTREAM_KEY = "real-upstream-key-1234567"


class Routing(ProxyCase):
    review_every = 1000

    async def test_query_string_is_forwarded_raw(self) -> None:
        await self.post(request_body(1), path="/t/trial-a/v1/messages?beta=true&x=%26y%3D1")
        self.assertEqual(self.up.requests[-1]["qs"], "beta=true&x=%26y%3D1")

    async def test_count_tokens_is_forwarded(self) -> None:
        async with self.client.post(f"{self.p_url}/t/trial-a/v1/messages/count_tokens?beta=true", json={"messages": []}) as r:
            self.assertEqual((r.status, (await r.json())["input_tokens"]), (200, 1200))
        self.assertEqual(self.up.requests[-1]["path"], "/v1/messages/count_tokens")

    async def test_non_object_json_body_passes_through(self) -> None:
        async with self.client.post(f"{self.p_url}/t/trial-a/v1/messages", data=b"[]",
                                    headers={"Content-Type": "application/json"}) as r:
            self.assertEqual(r.status, 200)
            await r.read()
        self.assertEqual(self.up.requests[-1]["raw"], b"[]")
        self.assertEqual(self.log("calls")[-1]["kind"], "other")

    async def test_gzip_request_body_is_forwarded_decompressed(self) -> None:
        body = json.dumps(request_body(1)).encode()
        async with self.client.post(f"{self.p_url}/t/trial-a/v1/messages", data=gzip.compress(body),
                                    headers={"Content-Type": "application/json", "Content-Encoding": "gzip"}) as r:
            self.assertEqual(r.status, 200)
        sent = self.up.requests[-1]
        self.assertEqual(sent["raw"], body)
        self.assertNotIn("content-encoding", {k.lower() for k in sent["headers"]})


class TrialTokens(ProxyCase):
    auth = AuthConfig(secret=SECRET, upstream_key=UPSTREAM_KEY)

    async def test_valid_token_is_swapped_for_the_upstream_key(self) -> None:
        token = trial_token(SECRET, "trial-a")
        status, data, _ = await self.post(request_body(5), headers={"x-api-key": token, "Authorization": f"Bearer {token}"})
        self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
        for r in self.up.requests:                      # the held turn and nothing else here
            self.assertEqual((r["headers"]["x-api-key"], r["headers"]["Authorization"]),
                             (UPSTREAM_KEY, f"Bearer {UPSTREAM_KEY}"))
            self.assertNotIn(token, json.dumps(r["headers"]))

    async def test_x_api_key_alone_is_accepted(self) -> None:
        token = trial_token(SECRET, "trial-a")             # protocol v4: harbor 0.26 leaves Claude Code only the API key
        status, data, _ = await self.post(request_body(5), headers={"x-api-key": token, "Authorization": ""})
        self.assertEqual((status, data.replace(KEEPALIVE, b"")), (200, self.original()))
        self.assertEqual(request_token({"Authorization": "Bearer ", "x-api-key": token}), token)
        self.assertIsNone(request_token({"Authorization": "Bearer ", "x-api-key": ""}))

    async def test_wrong_missing_or_other_trial_token_is_rejected(self) -> None:
        for headers in [{"x-api-key": trial_token(SECRET, "trial-b"), "Authorization": "Bearer x"},
                        {"x-api-key": "", "Authorization": ""},
                        {"x-api-key": "guess", "Authorization": f"Bearer {UPSTREAM_KEY}"}]:
            status, _, _ = await self.post(request_body(1), headers=headers)
            self.assertEqual(status, 401)
        self.assertEqual(self.up.requests, [])

    async def test_secrets_are_masked_for_the_teacher_and_in_logs(self) -> None:
        token = trial_token(SECRET, "trial-a")
        body = request_body(5)
        body["messages"][2]["content"][0]["content"] = (f"ANTHROPIC_API_KEY={token}\nVLLM_API_KEY={UPSTREAM_KEY}\n"
                                                        f"OTHER=sk-{'a' * 30}\nteacher=k-teacher")
        self.teacher.reply, self.up.completion_text = stuck(REFLECTION), CONTINUATION
        await self.post(body, headers={"x-api-key": token, "Authorization": f"Bearer {token}"})
        prompt = self.teacher.calls[-1]["json"]["messages"][0]["content"]
        logs = open(f"{self.tmp.name}/reviews.jsonl").read() + open(f"{self.tmp.name}/calls.jsonl").read()
        for secret in (token, UPSTREAM_KEY, "sk-" + "a" * 30, "k-teacher"):
            self.assertNotIn(secret, prompt)
            self.assertNotIn(secret, logs)
        self.assertIn("<redacted>", prompt)


class Deadlines(ProxyCase):
    hold_deadline_s, review_reserve_s, keepalive_s = 1.2, 0.6, 0.05

    async def test_long_generation_is_piped_unreviewed(self) -> None:
        self.up.chunk_delay = 0.03                       # ~70 chunks: about 2 s, longer than the 0.6 s budget
        status, data, _ = await self.post(request_body(5))
        self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
        self.assertLessEqual(data.count(KEEPALIVE), 0.6 / 0.05 + 3)     # keepalives stop when piping starts
        rec = self.log("reviews")[-1]
        self.assertTrue(rec["skipped"].startswith("generation still running"))
        self.assertEqual(rec["delivered"], "original (piped)")
        self.assertEqual(self.teacher.calls, [])

    async def test_hung_upstream_lets_the_agents_own_timeout_fire(self) -> None:
        self.up.hang_after_start = 5.0
        data = b""
        with self.assertRaises(asyncio.TimeoutError):
            async with self.client.post(f"{self.p_url}/t/trial-a/v1/messages", json=request_body(5),
                                        timeout=aiohttp.ClientTimeout(total=1.6)) as r:
                async for chunk in r.content.iter_any():
                    data += chunk
        self.assertTrue(data.startswith(self.original()[:data.index(b"\n\n") + 2]))     # message_start went out
        self.assertLessEqual(data.count(KEEPALIVE), 0.6 / 0.05 + 3)                   # then silence: no keepalives
        await asyncio.sleep(0.3)
        self.assertTrue(self.log("reviews")[-1]["skipped"].startswith("generation still running"))

    async def test_teacher_wait_counts_against_the_deadline(self) -> None:
        self.teacher.delay = 3.0
        t0 = time.monotonic()
        status, data, _ = await self.post(request_body(5))
        self.assertLess(time.monotonic() - t0, 1.2 + 0.5)
        self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
        self.assertIn("Timeout", self.log("reviews")[-1]["verdict"]["error"])


class UpstreamProblems(ProxyCase):
    async def test_broken_upstream_breaks_the_agents_stream(self) -> None:
        self.up.break_after = 1500
        with self.assertRaises(aiohttp.ClientPayloadError):
            await self.post(request_body(5))
        await asyncio.sleep(0.2)
        rec = self.log("reviews")[-1]
        self.assertEqual(rec["delivered"], "partial: upstream broke")
        self.assertEqual(self.teacher.calls, [])

    async def test_non_sse_answer_is_relayed_without_keepalives(self) -> None:
        self.up.content_type, self.up.first_event_delay = "application/json", 0.3
        status, data, _ = await self.post(request_body(5))
        self.assertNotIn(KEEPALIVE, data)
        self.assertEqual(data, self.original())
        self.assertTrue(self.log("reviews")[-1]["skipped"].startswith("upstream answered 200 application/json"))


class Logging(ProxyCase):
    async def test_a_failing_log_does_not_cut_delivery(self) -> None:
        self.proxy.recorder.reviews.close()
        self.teacher.reply, self.up.completion_text = stuck(REFLECTION), CONTINUATION
        status, data, _ = await self.post(request_body(5))
        msg, _ = parse(data)
        self.assertEqual([b["type"] for b in msg["content"]], ["thinking", "text", "tool_use"])
        self.assertGreaterEqual(self.proxy.recorder.failures, 1)

    async def test_odd_unicode_is_logged_as_ascii_and_rejected_in_a_reflection(self) -> None:
        self.teacher.reply = ('{"stuck": true, "level": "L1", "reflection": "Hmm \\ud83d broken", '
                              '"reason": "line\\u2028separator"}')
        await self.post(request_body(5))
        lines = open(f"{self.tmp.name}/reviews.jsonl", encoding="ascii").read().splitlines()
        rec = json.loads(lines[-1])
        self.assertIn("control characters", rec["verdict"]["error"])
        self.assertEqual(rec["delivered"], "original")

    async def test_log_files_are_private(self) -> None:
        await self.post(request_body(5))
        for name in ("calls.jsonl", "reviews.jsonl"):
            self.assertEqual(stat.S_IMODE(os.stat(f"{self.tmp.name}/{name}").st_mode), 0o600)


class TeacherProtocol(ProxyCase):
    breaker_failures = 2

    async def test_gzip_reply_is_read(self) -> None:
        self.teacher.gzip = True
        self.teacher.reply, self.up.completion_text = stuck(REFLECTION), CONTINUATION
        await self.post(request_body(5))
        self.assertEqual(self.log("reviews")[-1]["delivered"], "regenerated")
        self.assertEqual(self.teacher.calls[-1]["headers"]["Accept-Encoding"], "identity")

    async def test_template_slots_are_filled_once(self) -> None:
        body = request_body(5)
        body["messages"][2]["content"][0]["content"] = "{thinking}{action}" * 200
        await self.post(body)
        prompt = self.teacher.calls[-1]["json"]["messages"][0]["content"]
        self.assertIn("{thinking}{action}", prompt)
        self.assertLess(len(prompt), 20000)

    async def test_verdict_shapes(self) -> None:
        self.up.completion_text = CONTINUATION
        cases = [("string false", {"stuck": "false", "level": "L1", "reflection": "R is fine."}, "original", None),
                 ("list reflection", {"stuck": True, "level": "L1", "reflection": ["x"]}, "original", "not a string"),
                 ("int cut_after", {"stuck": True, "level": "L1", "reflection": REFLECTION, "cut_after": 5}, "regenerated", None),
                 ("short cut_after", {"stuck": True, "level": "L1", "reflection": REFLECTION, "cut_after": "T"}, "regenerated", None)]
        for i, (name, reply, delivered, err) in enumerate(cases):
            with self.subTest(name):
                self.teacher.reply = json.dumps(reply)
                await self.post(request_body(5), trial=f"shape-{i}")
                rec = self.log("reviews")[-1]
                self.assertEqual(rec["delivered"], delivered)
                if err:
                    self.assertIn(err, rec["verdict"]["error"])
                if delivered == "regenerated":
                    self.assertFalse(rec["regen"]["cut_applied"])

    async def test_teacher_error_text_is_scrubbed(self) -> None:
        self.teacher.status, self.teacher.error_text = 401, "invalid key k-teacher for this model"
        await self.post(request_body(5))
        err = self.log("reviews")[-1]["verdict"]["error"]
        self.assertIn("<redacted>", err)
        self.assertNotIn("k-teacher", err)

    async def test_circuit_breaker_stops_holding(self) -> None:
        self.teacher.status = 500
        for n in range(4):
            status, data, _ = await self.post(request_body(n))
            self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
        self.assertEqual(len(self.teacher.calls), 2)                   # turns 1 and 2; then paused
        main = [c for c in self.log("calls") if c["kind"] == "main"]
        self.assertEqual([c.get("reviewed") for c in main], [True, True, None, None])


class RegenChecks(ProxyCase):
    async def _check(self, completion: str, reason: str | None, thinking: str | None = None, trial: str = "t") -> dict:
        if thinking is not None:
            self.up.message = turn_message(thinking=thinking)
        self.teacher.reply, self.up.completion_text = stuck(REFLECTION), completion
        status, data, _ = await self.post(request_body(5), trial=trial)
        rec = self.log("reviews")[-1]
        if reason is None:
            self.assertEqual(rec["delivered"], "regenerated", rec.get("regen", {}).get("reason"))
        else:
            self.assertEqual(rec["delivered"], "original")
            self.assertIn(reason, rec["regen"]["reason"] if "regen" in rec else rec["verdict"]["error"])
            self.assertEqual(data.replace(KEEPALIVE, b""), self.original())
        return rec

    async def test_special_tokens_in_the_reflection(self) -> None:
        self.teacher.reply = stuck("Let me look at <|vision_start|> again.")
        await self.post(request_body(5))
        self.assertIn("markup", self.log("reviews")[-1]["verdict"]["error"])

    async def test_markup_in_the_kept_thinking(self) -> None:
        await self._check(CONTINUATION, "kept thinking", thinking="I will write <tool_call> by hand.\n")

    async def test_control_character_in_a_tool_call(self) -> None:
        await self._check("ok\n</think>\n\n<tool_call>\n<function=Bash>\n<parameter=command>\necho \x1b[31m\n"
                          "</parameter>\n</function>\n</tool_call>", "control characters")

    async def test_text_between_calls(self) -> None:
        await self._check(f"ok\n</think>\n\n{CALL_LS}\nNow the second one.\n{CALL_LS}", "text between")

    async def test_unfinished_last_call_after_a_complete_one(self) -> None:
        await self._check(f"ok\n</think>\n\n{CALL_LS}\n<tool_call>\n<function=Bash>\n<parameter=command>\ncat /et",
                          "unfinished")

    async def test_two_complete_calls_are_accepted(self) -> None:
        rec = await self._check(f"ok\n</think>\n\n{CALL_LS}\n{CALL_LS}", None)
        blocks = rec["regen"]["message"]["content"]
        self.assertEqual([b["type"] for b in blocks], ["thinking", "text", "tool_use", "tool_use"])
        self.assertEqual(blocks[1]["text"], "\n\n")


class SlotAfterDisconnect(ProxyCase):
    async def test_disconnect_during_the_teacher_keeps_the_slot(self) -> None:
        self.teacher.delay = 1.0
        with self.assertRaises(asyncio.TimeoutError):
            await self.post(request_body(5), timeout=0.4)
        await asyncio.sleep(1.0)
        self.teacher.delay = 0.0
        await self.post(request_body(5))                    # the agent's retry: same request, not held again
        self.assertEqual(len(self.teacher.calls), 1)
        self.assertEqual(self.log("calls")[-1].get("reviewed"), None)


class ConfigChecks(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.key = f"{self.tmp.name}/teacher.key"
        open(self.key, "w").write("k-teacher-file\n")

    def tearDown(self) -> None:
        self.tmp.cleanup()

    def load(self, **over) -> config_mod.ProxyConfig:
        cfg = {"listeners": [{"listen": "127.0.0.1:18200", "upstream": "http://127.0.0.1:8000"}],
               "log_dir": f"{self.tmp.name}/logs", "mode": "dry",
               "teacher": {"url": "http://127.0.0.1:9000", "model": "teacher-model", "key_file": self.key}}
        cfg.update(over)
        path = f"{self.tmp.name}/proxy.json"
        json.dump(cfg, open(path, "w"))
        return config_mod.load(path)

    def test_valid_config_loads(self) -> None:
        cfg = self.load(review_every=10, hold_deadline_s=1200)
        self.assertEqual((cfg.listeners[0].host, cfg.listeners[0].port, cfg.teacher.key), ("127.0.0.1", 18200, "k-teacher-file"))
        self.assertNotIn("k-teacher-file", repr(cfg))

    def test_bad_configs_fail_at_start(self) -> None:
        open(f"{self.tmp.name}/empty.key", "w").write("\n")
        cases = {"no host": {"listeners": [{"listen": "18200", "upstream": "http://h:1"}]},
                 "colon only": {"listeners": [{"listen": ":18200", "upstream": "http://h:1"}]},
                 "upstream query": {"listeners": [{"listen": "0.0.0.0:18200", "upstream": "http://h:1/v1?x=1"}]},
                 "unknown key": {"keepalive": 5},
                 "string number": {"review_every": "10"},
                 "deadline too long": {"hold_deadline_s": 3600},
                 "reserve too big": {"hold_deadline_s": 100, "review_reserve_s": 100},
                 "empty key": {"teacher": {"url": "http://t:1", "model": "m", "key_file": f"{self.tmp.name}/empty.key"}},
                 "teacher typo": {"teacher": {"url": "http://t:1", "model": "m", "key_file": self.key, "timeout": 5}},
                 "auth missing file": {"auth": {"secret_file": f"{self.tmp.name}/nope", "upstream_key_file": self.key}}}
        for name, over in cases.items():
            with self.subTest(name):
                with self.assertRaises((ValueError, OSError)):
                    self.load(**over)

    def test_auth_section(self) -> None:
        open(f"{self.tmp.name}/secret", "w").write("s3cret\n")
        cfg = self.load(auth={"secret_file": f"{self.tmp.name}/secret", "upstream_key_file": self.key})
        self.assertEqual((cfg.auth.secret, cfg.auth.upstream_key), (b"s3cret", "k-teacher-file"))


if __name__ == "__main__":
    unittest.main()
