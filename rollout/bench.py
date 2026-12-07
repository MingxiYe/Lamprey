#!/usr/bin/env python3
"""Batch runner: every task of a task list, k times, through the trial service.

  python3 -I bench.py <tasks.jsonl> <results.jsonl> --servers <url,...> --key-file <file> [--passes 4]
  python3 -I bench.py <tasks.jsonl> <results.jsonl> --agent oracle|nop [--passes 3]   # grading check, no model
  python3 -I bench.py <tasks.jsonl> <results.jsonl> --summary                          # numbers so far, no trials

<tasks.jsonl> has one JSON object per line with metadata.instance_id, metadata.task_dir and (optional)
metadata.docker_image and metadata.split. Each trial goes to the model server with the fewest trials running.
trial_service.py runs the trial (same harbor harness, Claude Code settings and time limit from its live.json,
verifier-dir guard). With BENCH_PROXY set, the agent talks to the teacher proxy instead of the model server directly.

- One JSON line per (task, pass) in <results.jsonl> once its outcome is final; a rerun skips the pairs with a valid
  result there and tries the others again (the summary keeps the last line of each pair).
- Infrastructure failures (no verifier result, or an exception other than the model's own outcomes below) are tried
  again, --attempts in all, then recorded with "valid": false. A timed-out trial is graded as it stands and is a
  valid result. While the trial service cannot be reached, nothing is counted: bench.py waits for it.
  A model server that stops answering its health check gets no new trials until it answers again.
- A task whose docker image is not on the machine yet is tried again every --image-recheck-sec, for at most
  --wait-images-hours; after that bench.py stops without a result line for it, so a rerun picks it up.
- New trials start at most --ramp per 15 s. Nothing new starts while more than half of the last 20 attempts were
  infrastructure failures, or while the disk holding --disk-path (default: the results) has less than --min-free-gb
  free; on a machine whose docker storage is on another disk, point --disk-path there.

Environment: BENCH_PROXY ("<server>=<proxy base url>,..."), BENCH_TRIAL_TOKEN_SECRET (file with the proxy's
trial-token secret). Standard library only. Writes <results.jsonl>; the summary goes to stdout.
"""
import argparse
import hashlib
import hmac
import json
import os
import random
import re
import secrets
import shutil
import signal
import threading
import time
import urllib.request
from collections import defaultdict
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("tasks")
ap.add_argument("results")
ap.add_argument("--agent", default="claude-code", choices=["claude-code", "oracle", "nop"],
                help="oracle / nop: harbor's built-in agents (reference solution / nothing), to check the grading")
ap.add_argument("--servers", default="")
ap.add_argument("--key-file", default="")
ap.add_argument("--passes", type=int, default=4)
ap.add_argument("--concurrency", type=int, default=96)
ap.add_argument("--attempts", type=int, default=3)
ap.add_argument("--wait-images-hours", type=float, default=8)
ap.add_argument("--image-recheck-sec", type=float, default=600)
ap.add_argument("--trial-service", default="http://127.0.0.1:18300")
ap.add_argument("--ramp", type=int, default=8)
ap.add_argument("--trial-timeout-sec", type=float, default=36000,
                help="how long to wait for one trial's answer; must exceed the live config's agent time limit plus "
                     "grading, because a request that gives up closes the connection and so cancels the trial")
ap.add_argument("--min-free-gb", type=float, default=150)
ap.add_argument("--disk-path", default=None, help="a path on the disk that must keep --min-free-gb free (default: "
                "the results file's directory)")
ap.add_argument("--summary", action="store_true")
args = ap.parse_args()

out = Path(args.results)
write_lock = threading.Lock()


def results() -> list[dict]:
    rows = {}
    for line in (open(out) if out.exists() else []):
        try:
            r = json.loads(line)
        except ValueError:                                 # a line cut off by a kill
            continue
        rows[(r["task"], r["pass"])] = r                   # the last line of each (task, pass) counts
    return list(rows.values())


def summary() -> dict:
    rows = results()
    valid = [r for r in rows if r["valid"]]
    per_task = defaultdict(list)
    for r in valid:
        per_task[r["task"]].append(r["reward"])
    mean = lambda xs: round(sum(xs) / len(xs), 3) if xs else None  # noqa: E731
    return {
        "trials": len(rows), "valid": len(valid), "invalid": len(rows) - len(valid),
        "invalid_by_type": {k: sum(1 for r in rows if not r["valid"] and (r.get("exception_type") or "?") == k)
                            for k in sorted({r.get("exception_type") or "?" for r in rows if not r["valid"]})},
        "mean_reward": mean([r["reward"] for r in valid]),
        "full_score_rate": mean([float(r["reward"] == 1.0) for r in valid]),
        "nonzero_rate": mean([float(r["reward"] > 0) for r in valid]),
        "timeout_rate": mean([float(bool(r.get("agent_timed_out"))) for r in valid]),
        "tasks": len(per_task),
        "verifier_leftovers": sum(1 for r in rows if r.get("verifier_leftovers")),
        "reward_file_not_root": sum(1 for r in rows if any(u != 0 for u in (r.get("reward_file_uids") or {}).values())),
        "submissions_kept": sum(1 for r in rows if r.get("submission")),
        "per_task": {t: v for t, v in sorted(per_task.items())},
    }


if args.summary:
    print(json.dumps(summary(), indent=1))
    raise SystemExit

MODEL = args.agent == "claude-code"
# The model's own outcomes are graded as they stand: the agent finished, ran out of time, tampered with the reward
# file (scored 0), or Claude Code gave up at its output or context limit. A stop at --max-turns (harbor reports it as
# a non-zero exit) counts too, read from Claude Code's own log (agent_stop).
# Anything else is an infrastructure failure and is tried again. One exception: Claude Code ended by a signal (exit
# 143 SIGTERM / 137 SIGKILL) before its time ran out. A model that kills every process whose command line matches a
# word from the task text also kills Claude Code itself (harbor puts the task text on claude's own command line);
# that is the model's result, graded as it stands.
MODEL_OUTCOMES = (None, "AgentTimeoutError", "RewardTampering", "OutputTokenExceededError", "ContextWindowExceededError")
SELF_KILLED = re.compile(r"Command failed \(exit (137|143)\)")
servers = args.servers.split(",") if MODEL else []
key = Path(args.key_file).read_text().strip() if MODEL else None
tasks = [json.loads(line) for line in open(args.tasks) if line.strip()]
done = {(r["task"], r["pass"]) for r in results() if r["valid"]}
pending = [(t, p) for t in tasks for p in range(args.passes) if (t["metadata"]["instance_id"], p) not in done]
random.Random(0).shuffle(pending)                         # mixes long and short tasks over the run
pending.sort(key=lambda job: -job[1])                     # but pass by pass (pop() takes from the end), so each
                                                          # finished pass is a whole result, also when a run stops early
running = {s: 0 for s in servers}
recent: list = []                                        # last 20 attempts: True = infrastructure failure
healthy_until = {s: 0.0 for s in servers}                # time until which a server's last health check holds
lock = threading.Lock()


def log(msg: str) -> None:
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def wait_for_servers(limit_sec: float = 1800) -> None:
    """Wait until every model server answers, or, after 15 minutes, start with those that do."""
    t0 = time.time()
    while True:
        up = [s for s in servers if ok(s)]
        if len(up) == len(servers) or (up and time.time() - t0 > 900):
            log(f"{len(up)} of {len(servers)} model servers up")
            return
        if time.time() - t0 > limit_sec:
            raise SystemExit(f"no model server up after {limit_sec:.0f} s")
        time.sleep(15)


def ok(url: str) -> bool:
    try:
        with urllib.request.urlopen(url + "/health", timeout=10) as r:
            return r.status == 200
    except Exception:
        return False


_cap = {"value": 1, "until": 0.0}


def in_flight_cap() -> int:
    """The trial service's current limit of trials at once (its live.json), at most --concurrency. A request beyond it
    would wait in the service's queue, and the wait would count against the request's timeout."""
    if time.time() >= _cap["until"]:
        try:
            with urllib.request.urlopen(args.trial_service + "/health", timeout=10) as r:
                _cap["value"] = int(json.loads(r.read())["live"]["max_concurrent_trials"])
        except Exception:
            pass
        _cap["until"] = time.time() + 60
    return min(args.concurrency, _cap["value"])


def pick_server() -> str | None:
    """The answering model server with the fewest trials running; waits while none answers."""
    if not MODEL:
        return None
    while True:
        with lock:
            order = sorted(servers, key=lambda s: running[s])
        for s in order:
            if time.time() < healthy_until[s] or ok(s):
                with lock:
                    healthy_until[s] = time.time() + 60
                    running[s] += 1
                return s
        log("no model server answers its health check; waiting")
        time.sleep(60)


def record(row: dict) -> None:
    with write_lock, open(out, "a") as f:
        f.write(json.dumps(row) + "\n")


def _route(server: str, trial: str) -> dict:
    """Where the agent of one trial talks to, and with which key. BENCH_PROXY ("<server>=<proxy>,..."): the teacher
    proxy at <proxy>/t/<trial> instead of the model server. BENCH_TRIAL_TOKEN_SECRET (a file): the key is the trial
    token the proxy checks (teacher_proxy/auth.py: HMAC-SHA256(secret, trial)[:40]) instead of the model server's key.
    Neither set: the model server and its key."""
    url, sid = server, key
    if os.environ.get("BENCH_PROXY"):
        url = dict(p.split("=", 1) for p in os.environ["BENCH_PROXY"].split(","))[server] + "/t/" + trial
    if os.environ.get("BENCH_TRIAL_TOKEN_SECRET"):
        secret = Path(os.environ["BENCH_TRIAL_TOKEN_SECRET"]).read_bytes().strip()
        sid = hmac.new(secret, trial.encode(), hashlib.sha256).hexdigest()[:40]
    return {"api_key": sid, "base_url": url}


def run_job(task: dict, p: int) -> str:
    md = task["metadata"]
    name = md["instance_id"]
    attempt = 0
    while attempt < args.attempts:
        attempt += 1
        server = pick_server()
        try:
            body = {"task_dir": md["task_dir"], "docker_image": md.get("docker_image"),
                    "trial_name": f"lamprey-{'rollout' if MODEL else args.agent}-{name}-p{p}-a{attempt}-{secrets.token_hex(3)}"}
            body.update(_route(server, body["trial_name"]) if MODEL else {"agent": args.agent})
            req = urllib.request.Request(args.trial_service + "/trial", headers={"Content-Type": "application/json"},
                                         data=json.dumps(body).encode())
            with urllib.request.urlopen(req, timeout=args.trial_timeout_sec) as r:
                res = json.loads(r.read())
        except Exception as e:
            res = {"verified": False, "exception_type": f"bench:{type(e).__name__}",
                   "exception_message": str(e)[:300]}
        finally:
            if server:
                with lock:
                    running[server] -= 1
        if res.get("exception_type") == "ImageMissing":
            return "image_missing"
        if str(res.get("exception_type")).startswith("bench:") and not ok(args.trial_service):   # service down: not a try
            log(f"{name} pass {p}: trial service unreachable ({res.get('exception_message')}); waiting")
            while not ok(args.trial_service):
                time.sleep(30)
            attempt -= 1
            continue
        self_killed = (res.get("exception_type") == "NonZeroAgentExitCodeError" and not res.get("agent_timed_out")
                       and SELF_KILLED.search(str(res.get("exception_message") or "")))
        valid = bool(res.get("verified")) and (res.get("exception_type") in MODEL_OUTCOMES or bool(self_killed)
                                               or res.get("agent_stop") in ("error_max_turns", "output_token_budget"))
        with lock:
            recent.append(not valid)
            del recent[:-20]
        if valid or attempt == args.attempts:
            record({"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": name, "pass": p, "split": md.get("split"),
                    "agent": args.agent, "valid": valid, "attempts": attempt, "server": server,
                    "reward": float(res["reward"]) if valid else None,
                    **{k: res.get(k) for k in ("exception_type", "exception_message", "agent_timed_out",
                                               "elapsed_sec", "trial_name", "verifier_leftovers",
                                               "reward_file_uids", "submission", "tampered", "agent_stop",
                                               "n_input_tokens", "n_output_tokens", "agent_steps")}})
            log(f"{name} pass {p}: {'reward %.3f' % float(res['reward']) if valid else 'invalid'} "
                f"({res.get('exception_type')}, attempt {attempt})")
            return "done"
        log(f"{name} pass {p}: infrastructure failure {res.get('exception_type')} (attempt {attempt}); again")
    return "done"


# On SIGTERM / SIGHUP (tmux kill-session) / SIGINT: exit at once. The open connections close, so the trial service
# cancels those trials and harbor removes their containers.
for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
    signal.signal(sig, lambda *_: (log("stopping"), os._exit(1)))

if MODEL:
    wait_for_servers()
log(f"{len(pending)} trials to run ({len(done)} already done), at most {args.concurrency} at once "
    f"(now {in_flight_cap()}, the trial service's limit)")
deadline = time.time() + args.wait_images_hours * 3600
waiting: list = []                                         # jobs whose image is not here yet
next_check = 0.0
next_pause_log = 0.0
pool = ThreadPoolExecutor(args.concurrency)
futures: dict = {}
while pending or futures or waiting:
    if waiting and time.time() >= next_check:
        if time.time() > deadline:
            log(f"stopped waiting for images after {args.wait_images_hours} h; {len(waiting)} trials not run: "
                + " ".join(sorted({t["metadata"]["instance_id"] for t, _ in waiting})))
        else:
            pending.extend(waiting)
            log(f"{len(waiting)} trials whose image was missing go again; {len(pending)} pending, {len(futures)} running")
        waiting.clear()
        next_check = time.time() + args.image_recheck_sec
    with lock:
        failing = len(recent) == 20 and sum(recent) > 10
    low_disk = shutil.disk_usage(args.disk_path or out.parent).free < args.min_free_gb * 1e9
    if failing or low_disk:
        if time.time() >= next_pause_log:
            log("PAUSED: " + ("more than half of the last 20 attempts were infrastructure failures" if failing
                              else f"less than {args.min_free_gb:.0f} GB free on {args.disk_path or out.parent}")
                + "; no new trials")
            next_pause_log = time.time() + 600
        if failing and not futures:                       # nothing left to tell a recovery: try again later
            time.sleep(300)
            with lock:
                recent.clear()
    else:
        started = 0
        cap = in_flight_cap()
        while pending and len(futures) < cap and started < args.ramp:
            job = pending.pop()
            futures[pool.submit(run_job, *job)] = job
            started += 1
    ramping = bool(pending) and len(futures) < in_flight_cap() and not (failing or low_disk)
    if not futures:
        time.sleep(max(1.0, min(60.0, next_check - time.time())))
        continue
    finished, _ = wait(futures, timeout=15 if ramping else 60, return_when=FIRST_COMPLETED)
    for f in finished:
        job = futures.pop(f)
        if f.result() == "image_missing":
            waiting.append(job)
pool.shutdown()
s = summary()
s.pop("per_task")
log("finished: " + json.dumps(s))
