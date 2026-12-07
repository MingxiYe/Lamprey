#!/usr/bin/env python3
"""Harbor trial service: runs one harbor trial per HTTP request.

A client (bench.py) asks this service to run one trial of a task. The trial uses the task's own container, network
policy and verifier, with the Claude Code agent from agent.py. The agent's model requests go to the URL given in the
request (the teacher proxy's per-trial URL, or a model server), with the given key. The reward is the verifier's own
result; harbor runs the verifier after an agent timeout too.

  POST /trial   {"task_dir", "api_key", "base_url", "trial_name", "docker_image", "agent_env"}  ->  {"reward", "rewards", "exception_type", ...}
                (agent_env, optional: extra Claude Code environment for this trial, on top of the live config's)
                {"task_dir", "trial_name", "agent": "oracle" | "nop"}: harbor's built-in agents instead (the task's reference
                solution / nothing), for checking that every task grades correctly under this same harness
  GET  /health
  GET  /phase   {"after_agent": [trial names whose agent has ended and that are being graded]}

A task whose docker image is not on the machine yet is answered at once with exception_type "ImageMissing" and no
trial; the client tries the task again later.

Settings that may change while a run is going (agent time limit, trials at once, extra agent env, agent class and
kwargs, whether to keep the agent's files, the main container's CPUs and memory) are read from the live config file
for every trial. harbor_guard.py patches harbor's Trial: the verifier dir is emptied and locked before the tests, the
agent's files are kept in <trial>/submission/, and the container's network stays closed between and after the phases.

  PYTHONPATH=<dir with agent.py> python trial_service.py --trials-dir <dir> --live <live.json> [--port 18300]

(no python -I here: harbor imports the agent module through PYTHONPATH)

Creates: one harbor trial directory per request under --trials-dir (agent logs, verifier output, result.json) and a
JSONL record of finished trials. Starts and removes the task containers through harbor.
"""
import argparse
import asyncio
import hashlib
import inspect
import json
import logging
import math
import os
import signal
import time
import tomllib
from pathlib import Path
from urllib.parse import urlparse

import yaml

import harbor.trial.trial as harbor_trial
from harbor.environments.base import BaseEnvironment
from harbor.models.trial.config import AgentConfig, EnvironmentConfig, TaskConfig, TrialConfig
from harbor.trial.hooks import TrialEvent
from harbor.trial.trial import Trial

import harbor_guard  # noqa: F401  (patches harbor's Trial: reward-file guard and submission snapshot, see there)

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=18300)
ap.add_argument("--trials-dir", required=True)
ap.add_argument("--live", required=True)
ap.add_argument("--record", default=None, help="JSONL with one line per finished trial (default: <trials-dir>/trials.jsonl)")
ap.add_argument("--kvm-gid", type=int, default=None,
                help="group id that owns /dev/kvm on this machine, added to the main container of tasks that need /dev/kvm "
                     "where the device is not open to all users (e.g. root:kvm 0660)")
args = ap.parse_args()
RECORD = Path(args.record or Path(args.trials_dir) / "trials.jsonl")
# harbor sets no process limit on task containers, so a fork bomb or a runaway fuzzer in one of them could use up the
# host's process ids. 8192 leaves room for build jobs and servers that start a thread per CPU core. Threads count
# against the limit.
PIDS_LIMIT = int(os.environ.get("ROLLOUT_PIDS_LIMIT", "8192"))
PIDS_COMPOSE = Path(args.trials_dir) / "compose-pids-limit.yaml"   # extra compose file for harbor's "main" service
# Live setting "unprivileged_kvm" (on by default): some tasks ask for a privileged main container, which they need for
# /dev/kvm. Privileged mode also turns seccomp and AppArmor off and grants every capability, so code the agent runs
# in the container instead of inside its VM meets the host's kernel with nothing in between. With the setting on, such a
# task runs unprivileged with only /dev/kvm passed in.
KVM_COMPOSE = Path(args.trials_dir) / "compose-unprivileged-kvm.yaml"

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
log = logging.getLogger("trial_service")

# Agent environment defaults; agent.py's PROTOCOL_ENV overrides these names inside the agent.
AGENT_ENV = {
    "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "262144",
    "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "70",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "65536",
}
# Secret scrubbing turned off. After each trial harbor would replace the values of agent env vars whose names look
# secret (KEY, TOKEN, ...) with [REDACTED] in every file of the trial dir. Here the only such value is the ephemeral
# per-trial token; the real model key never enters the container (the proxy adds it). The masking also corrupted
# settings values in the logs (e.g. a context-window number), which broke reading the stop reason. Scan trial
# directories for credentials before sharing them.
harbor_trial.is_sensitive_env_key = lambda key: False
Trial._scrub_jobs_dir = lambda self: None
# harbor 0.26 no longer bind-mounts the trial's log dirs (/logs/agent, /logs/verifier, ...) by default: it copies them
# out after each phase, so the copies belong to the host user. harbor_guard's reward-file owner check (and reading the
# agent's logs while it runs) assume the mounts of earlier harbor versions. Turn them back on where harbor has the
# switch.
ENV_KWARGS = {"auto_mounting": True} if "auto_mounting" in inspect.signature(BaseEnvironment.__init__).parameters else {}
DEFAULTS = {"agent_timeout_sec": 3600, "max_concurrent_trials": 96, "agent_env": {}, "keep_submissions": True,
            "unprivileged_kvm": True,
            "override_cpus": None, "override_memory_mb": None,   # main container's CPUs / memory instead of the task's
            "agent_import_path": "agent:ClaudeCodeAgent",
            "agent_kwargs": {},                       # e.g. {"max_turns": 200}
            "model_name": "student"}                  # the model id Claude Code is told; the server serves its own

running = 0
after_agent: set[str] = set()                             # trials whose agent has ended (being graded), for GET /phase
stopping = False                                            # set on SIGTERM / SIGHUP / SIGINT: no new trials
slots = asyncio.Condition()
trial_tasks: set = set()                                    # cancelled on shutdown so harbor removes their containers


_last_live = dict(DEFAULTS)


def live() -> dict:
    """The live settings; while the file cannot be read (e.g. half written), the last good ones."""
    global _last_live
    try:
        _last_live = {**DEFAULTS, **json.loads(Path(args.live).read_text())}
    except Exception as e:
        log.warning("live config unreadable (%r); keeping the last good settings", e)
    return _last_live


async def acquire() -> None:
    global running
    async with slots:
        while running >= int(live()["max_concurrent_trials"]) and not stopping:
            try:                                            # re-read the limit every 30 s while waiting
                await asyncio.wait_for(slots.wait(), 30)
            except asyncio.TimeoutError:
                pass
        running += 1


async def release() -> None:
    global running
    async with slots:
        running -= 1
        slots.notify_all()


async def run_trial(req: dict) -> dict:
    cfg = live()
    if req.get("agent") in ("oracle", "nop"):
        agent = AgentConfig(name=req["agent"], override_timeout_sec=float(cfg["agent_timeout_sec"]))
    else:
        agent = AgentConfig(
            import_path=cfg["agent_import_path"],
            kwargs=cfg["agent_kwargs"],
            model_name=cfg["model_name"],
            # the key goes out both as x-api-key and as a Bearer token (vLLM's --api-key only accepts Bearer)
            env={**AGENT_ENV, **cfg["agent_env"], **{str(k): str(v) for k, v in (req.get("agent_env") or {}).items()},
                 "ANTHROPIC_BASE_URL": req["base_url"],
                 "ANTHROPIC_API_KEY": req["api_key"], "ANTHROPIC_AUTH_TOKEN": req["api_key"]},
            extra_allowed_hosts=[urlparse(req["base_url"]).hostname],
            override_timeout_sec=float(cfg["agent_timeout_sec"]),
        )
    config = TrialConfig(
        task=TaskConfig(path=Path(req["task_dir"])),
        trial_name=req["trial_name"],
        trials_dir=Path(args.trials_dir),
        agent=agent,
        environment=EnvironmentConfig(type="docker", force_build=False, delete=True, kwargs=ENV_KWARGS, extra_docker_compose=[pids_compose(req["task_dir"])] + (
            [KVM_COMPOSE] if cfg["unprivileged_kvm"] and privileged(req["task_dir"]) else []),
            override_cpus=cfg["override_cpus"], override_memory_mb=cfg["override_memory_mb"]),
    )
    t0 = time.time()
    trial = await Trial.create(config)
    trial.guard_keep_submission = bool(cfg["keep_submissions"])
    name = req["trial_name"]

    async def agent_ended(_event) -> None:                # harbor's AGENT_END, also after a timeout or an agent error
        after_agent.add(name)

    trial.add_hook(TrialEvent.AGENT_END, agent_ended)
    try:
        result = await trial.run()
    finally:
        after_agent.discard(name)
    rewards = (result.verifier_result.rewards if result.verifier_result else None) or {}
    reward = float(rewards.get("reward", next(iter(rewards.values()), 0.0))) if rewards else 0.0
    reward = min(1.0, max(0.0, reward)) if math.isfinite(reward) else 0.0   # the tasks' rewards are in [0, 1]
    exc = result.exception_info
    agent = result.agent_result
    verified = result.verifier_result is not None
    # The agent wrote a reward file itself (found before the tests, or written by something else during them):
    # a valid outcome with reward 0, not an infrastructure failure, so tampering earns nothing.
    tampered = bool(exc and exc.exception_type == "RewardTampering") or getattr(trial, "guard_reward_tampering", False) or any(
        name in ("reward.json", "reward.txt") for name in (getattr(trial, "guard_verifier_leftovers", None) or []))
    if tampered:
        reward, rewards, verified = 0.0, {"reward": 0.0}, True
    out = {
        "reward": reward,
        "rewards": rewards,
        "verified": verified,
        "tampered": tampered,
        "exception_type": exc.exception_type if exc else None,
        "verifier_exception": getattr(trial, "guard_verifier_exception", None),   # harbor keeps only the first exception
        "exception_message": exc.exception_message[:500] if exc else None,
        "agent_timed_out": bool(exc and exc.exception_type == "AgentTimeoutError"),
        "agent_timeout_sec": float(cfg["agent_timeout_sec"]),
        "elapsed_sec": round(time.time() - t0, 1),
        "trial_name": result.trial_name,
        # files found in the verifier dir before the tests (normally none) and the owners of the reward files
        "verifier_leftovers": getattr(trial, "guard_verifier_leftovers", None),
        "reward_file_uids": getattr(trial, "guard_reward_file_uids", None),
        "submission": getattr(trial, "guard_submission", None),
        "agent_stop": agent_stop(Path(args.trials_dir) / result.trial_name),
        "n_input_tokens": result.agent_result.n_input_tokens if result.agent_result else None,
        "n_output_tokens": result.agent_result.n_output_tokens if result.agent_result else None,
        "agent_steps": agent_steps(Path(args.trials_dir) / result.trial_name),
    }
    with open(RECORD, "a") as f:                          # one line per trial, for analysis after the run
        f.write(json.dumps({
            "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "task": Path(req["task_dir"]).name, **out}) + "\n")
    return out


def agent_stop(trial_dir: Path) -> str | None:
    """Claude Code's own reason for stopping: the subtype of the last `result` line of its stream-json log (success,
    error_max_turns, error_during_execution, ...); None when there is none. harbor reports a stop at --max-turns only
    as a non-zero exit, like a crash, named after the last error-like phrase anywhere in the log, so the reason is
    read here."""
    stop = None
    try:
        with open(trial_dir / "agent" / "claude-code.txt", errors="replace") as f:
            for line in f:
                if line.startswith("{") and '"result"' in line:
                    try:
                        m = json.loads(line)
                    except ValueError:
                        continue
                    if m.get("type") == "result":
                        stop = m.get("subtype")
    except OSError:
        pass
    return stop


def agent_steps(trial_dir: Path) -> int | None:
    """Main-conversation turns, what --max-turns counts: distinct assistant message ids without a parent tool use in
    Claude Code's stream-json log (the trajectory file's step count also counts sub-agent steps). None without a log."""
    ids = set()
    try:
        with open(trial_dir / "agent" / "claude-code.txt", errors="replace") as f:
            for line in f:
                if not line.startswith("{") or '"assistant"' not in line:
                    continue
                try:
                    m = json.loads(line)
                except ValueError:
                    continue
                i = (m.get("message") or {}).get("id")
                if m.get("type") == "assistant" and not m.get("parent_tool_use_id") and i:
                    ids.add(i)
    except OSError:
        return None
    return len(ids)


async def image_state(ref: str) -> str:
    """'present', 'missing', or 'error: ...' when docker itself fails (daemon down, permissions)."""
    proc = await asyncio.create_subprocess_exec("docker", "image", "inspect", ref,
                                                stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.PIPE)
    _, err = await proc.communicate()
    if proc.returncode == 0:
        return "present"
    return "missing" if b"No such image" in err else "error: " + err.decode(errors="replace").strip()[:200]


def pids_compose(task_dir: str) -> Path:
    """An extra compose file that sets the process limit on main and on every other service of the task's own compose
    file (target and helper services); the services' names differ per task, so one file per set of names. A service
    that sets its own limit keeps it. compose refuses a service whose limits are given both ways with different values,
    and counts a limit missing from a deploy.resources.limits block as a different value. So a
    service whose task compose has a deploy.resources.limits block gets the limit there, and
    every other service, main included (harbor sets main's `cpus` and `mem_limit`), gets `pids_limit`."""
    compose = Path(task_dir) / "environment" / "docker-compose.yaml"
    services = (yaml.safe_load(compose.read_text()) or {}).get("services") or {} if compose.is_file() else {}
    services = {n: svc for n, svc in services.items() if isinstance(svc, dict)}
    limits = {n: ((svc.get("deploy") or {}).get("resources") or {}).get("limits") for n, svc in services.items()}
    own = {n for n, svc in services.items() if svc.get("pids_limit") or (limits[n] or {}).get("pids")}
    names = sorted(({"main"} | set(services)) - own)
    in_deploy = {n for n in names if n != "main" and limits.get(n)}
    # the file's content follows from its name (a ".d" service gets the limit under deploy), so tasks never fight
    key = "-".join(n + ".d" * (n in in_deploy) for n in names)
    if len(key) > 100:                                         # long sets of names: a cut name could be shared
        key = key[:80] + "-" + hashlib.sha256(key.encode()).hexdigest()[:12]
    path = PIDS_COMPOSE.with_name(f"compose-pids-{key}.yaml")
    text = "services:\n" if names else "services: {}\n"
    for n in names:
        if n in in_deploy:
            text += f"  {n}:\n    deploy:\n      resources:\n        limits:\n          pids: {PIDS_LIMIT}\n"
        else:
            text += f"  {n}:\n    pids_limit: {PIDS_LIMIT}\n"
    if not path.exists() or path.read_text() != text:          # files from an earlier version are rewritten
        tmp = path.with_suffix(f".tmp{os.getpid()}")
        tmp.write_text(text)
        os.replace(tmp, path)
    return path


def privileged(task_dir: str) -> bool:
    compose = Path(task_dir) / "environment" / "docker-compose.yaml"
    services = (yaml.safe_load(compose.read_text()) or {}).get("services") or {} if compose.is_file() else {}
    return bool((services.get("main") or {}).get("privileged"))


def task_images(task_dir: str) -> list[str]:
    """Every image a task runs: its environment, a separate verifier's, and those in its compose files. A service that
    compose may build is left out, unless its image is pinned by digest (a prebuilt image is expected; a build here
    cannot fetch its base image)."""
    d = Path(task_dir)
    cfg = tomllib.loads((d / "task.toml").read_text())
    refs = [cfg.get("environment", {}).get("docker_image"),
            cfg.get("verifier", {}).get("environment", {}).get("docker_image")]
    for compose in (d / "environment" / "docker-compose.yaml", d / "tests" / "docker-compose.yaml"):
        if compose.is_file():
            services = (yaml.safe_load(compose.read_text()) or {}).get("services") or {}
            refs += [svc.get("image") for svc in services.values()
                     if isinstance(svc, dict) and ("build" not in svc or "@sha256:" in str(svc.get("image")))]
    return sorted({r for r in refs if r and "$" not in r})


async def respond(writer, status: int, obj: dict) -> None:
    data = json.dumps(obj).encode()
    writer.write(b"HTTP/1.1 %d %s\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n"
                 % (status, b"OK" if status == 200 else b"Error", len(data)) + data)
    await writer.drain()


async def handle(reader, writer) -> None:
    try:
        method, path, _ = (await reader.readline()).decode().split(" ", 2)
        headers = {}
        while (line := await reader.readline()) not in (b"\r\n", b"\n", b""):
            k, v = line.decode().split(":", 1)
            headers[k.strip().lower()] = v.strip()
        body = await reader.readexactly(int(headers.get("content-length", "0")))
        if method == "GET" and path == "/health":
            await respond(writer, 200, {"ok": not stopping, "pid": os.getpid(), "trials_dir": args.trials_dir,
                                        "live_path": args.live, "running": running, "live": live()})
            return
        if method == "GET" and path == "/phase":            
            await respond(writer, 200, {"after_agent": sorted(after_agent)})
            return
        if method != "POST" or path != "/trial":
            await respond(writer, 404, {"error": "not found"})
            return
        req = json.loads(body)
        states = {ref: await image_state(ref) for ref in task_images(req["task_dir"])}
        errors = [f"{ref}: {state}" for ref, state in states.items() if state.startswith("error")]
        if errors:                                          # not a missing image: an infrastructure failure
            await respond(writer, 503, {"error": "docker image inspect failed: " + "; ".join(errors)[:500]})
            return
        missing = [ref for ref, state in states.items() if state == "missing"]
        if missing:
            log.info("%s: image %s not here yet; no trial", req.get("trial_name"), " ".join(missing))
            await respond(writer, 200, {"reward": 0.0, "rewards": {}, "verified": False, "exception_type": "ImageMissing",
                                        "exception_message": " ".join(missing), "trial_name": req.get("trial_name")})
            return
        await acquire()
        try:
            if stopping:                                    # a slot freed by the shutdown: start nothing new
                await respond(writer, 503, {"error": "trial service stopping"})
                return
            if reader.at_eof():                             # the client left while this request waited for a slot
                return
            trial = asyncio.create_task(run_trial(req))
            trial_tasks.add(trial)
            trial.add_done_callback(trial_tasks.discard)

            async def hung_up() -> None:                    # only the end of the connection counts, not stray bytes
                while await reader.read(1024):
                    pass

            closed = asyncio.create_task(hung_up())         # the client hung up (sample aborted): stop the trial
            done, _ = await asyncio.wait({trial, closed}, return_when=asyncio.FIRST_COMPLETED)
            if trial not in done:
                if not trial.cancelling():                  # a second cancel would cut harbor's teardown short
                    trial.cancel()
                await asyncio.gather(trial, return_exceptions=True)
                log.info("%s: client closed the connection; trial cancelled", req.get("trial_name"))
                return
            closed.cancel()
            try:
                out = trial.result()
            except Exception as e:
                log.exception("%s: trial failed", req.get("trial_name"))
                await respond(writer, 500, {"error": repr(e)[:500]})
                return
            log.info("%s: reward=%s exception=%s %.0fs", out["trial_name"], out["reward"], out["exception_type"], out["elapsed_sec"])
            await respond(writer, 200, out)
        finally:
            await release()
    except Exception:
        log.exception("bad request")
    finally:
        writer.close()


async def main() -> None:
    PIDS_COMPOSE.parent.mkdir(parents=True, exist_ok=True)
    PIDS_COMPOSE.write_text(f"services:\n  main:\n    pids_limit: {PIDS_LIMIT}\n")
    # The agent runs as a normal user; where /dev/kvm is root:kvm 0660 it needs the kvm group too
    KVM_COMPOSE.write_text("services:\n  main:\n    privileged: false\n    devices:\n      - /dev/kvm:/dev/kvm\n"
                           + (f"    group_add:\n      - \"{args.kvm_gid}\"\n" if args.kvm_gid is not None else ""))
    server = await asyncio.start_server(handle, args.host, args.port)
    log.info("trial service on %s:%d, trials in %s, live config %s: %s", args.host, args.port, args.trials_dir, args.live, live())
    # Killing the service mid-trial would leave task containers and their networks behind, which use up docker's
    # address pools. On SIGTERM / SIGHUP (tmux kill-session) / SIGINT: cancel the running trials, let harbor
    # tear their environments down, then exit.
    # A trial is cancelled once only: a second cancel lands in harbor's shielded environment stop and abandons it.
    # Harbor's own stop tasks are waited for too, so no `docker compose down` is cut short.
    global stopping
    stop = asyncio.Event()
    for sig in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
        asyncio.get_running_loop().add_signal_handler(sig, stop.set)
    async with server:
        await stop.wait()
        stopping = True
        server.close()
        log.info("stopping: cancelling %d running trials so harbor removes their containers", len(trial_tasks))
        while trial_tasks:
            for t in list(trial_tasks):
                if not t.cancelling():
                    t.cancel()
            await asyncio.gather(*list(trial_tasks), return_exceptions=True)
        others = [t for t in asyncio.all_tasks() if t is not asyncio.current_task()]
        if others:
            await asyncio.wait(others, timeout=600)
        log.info("stopped")


asyncio.run(main())
