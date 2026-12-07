"""Three patches to harbor's Trial, applied when this module is imported (trial_service.py imports it).

1. Reward-file guard. harbor runs a single-step task's tests inside the agent's own container ("shared" verifier) and
   bind-mounts the trial's verifier dir at /logs/verifier there, mode 777, from container start. It empties that dir
   before the tests only for separate and multi-step verifiers, and it reads reward.json before reward.txt; most tasks'
   tests write only reward.txt and never delete reward.json. So a reward.json written by the agent's processes during
   its turn, after its time ran out (harbor stops only the docker exec client), or by its code while the tests run it
   (tests that run the agent's output as the agent user), would become the reward. Before the tests:
     - processes of the agent user are killed (skipped when the agent runs as root), except the container's own
       keepalive: harbor's `sh -c "sleep infinity"` runs as the image's user, which may be the agent, and killing its
       `sleep` ends PID 1 and so the container. This kill runs right after the agent's turn too, before the snapshot;
     - the dir is emptied as root, as harbor does for the other verifier modes;
     - when the tests run as root, the dir is made root's, mode 755 (harbor's chmod 777 undoes that), so code the
       tests run as the agent cannot write it either.
   After the tests, a reward file owned by the agent's uid (when the tests run under another uid) ends the trial with
   RewardTampering and sets trial.guard_reward_tampering, which the trial service scores 0 (so tampering is not
   rewarded, and not dropped as an infrastructure failure, also when the agent's timeout is the trial's first
   exception). Only the agent's user counts: some tests write the reward as their own user. Files found in the dir
   before emptying are kept in <trial>/verifier-leftovers/ (regular files up to 10 MB) and listed in
   trial.guard_verifier_leftovers.

2. Submission snapshot. What the agent leaves in its container is lost when harbor removes the container, unless the
   task declares it as an artifact. Right after the agent's turn, before artifacts are collected and before the tests,
   the files the agent added or changed (docker diff of the main container, harbor's mounts and the agent CLI's own
   state left out) are copied to <trial>/submission/: files.tar (smallest first, files up to 10 MB, 100 MB in all),
   docker-diff.txt and manifest.json (what was skipped, with sizes). Read-only for the container; never fails the
   trial. Off for a trial with trial.guard_keep_submission = False.

3. Network closed between phases. harbor sets the agent's network policy for the agent's turn and the tests' policy
   for the tests, and in between (artifacts, snapshot) and after each it puts back the task's [environment] policy,
   which may be public: a process the agent left behind could then fetch files, e.g. a known answer for the tests to
   find, before it is killed. When the task's environment has harbor's egress control, the network now stays closed
   (harbor's "deny-all": no TCP or UDP to other hosts) after each phase, and each phase still gets the policy the
   task asks for.
"""
import asyncio
import contextlib
import json
import logging
import os
import shlex
import shutil
import stat
from pathlib import Path

from harbor.environments.docker.docker import _sanitize_docker_compose_project_name
from harbor.models.task.config import NetworkMode, NetworkPolicy
from harbor.models.trial.paths import EnvironmentPaths
from harbor.trial.trial import Trial

log = logging.getLogger("harbor_guard")


class RewardTampering(RuntimeError):
    """A reward file was written by something other than the tests."""

LEFTOVER_FILE_MAX, LEFTOVERS_MAX = 10 << 20, 50 << 20
SNAP_MAX_PATHS, SNAP_MIN_FREE = 50_000, 50 << 30           # files considered; free disk needed to keep a snapshot
# Run as the agent user: kill every process it may signal except PID 1, this shell, and `sleep` children of PID 1
# (the keepalive). Only /proc and shell built-ins, so it works in any image.
KILL_AGENT_PROCESSES = r'''for d in /proc/[0-9]*; do
  p=${d#/proc/}
  { [ "$p" = 1 ] || [ "$p" = $$ ]; } && continue
  pp=; while read -r k v; do [ "$k" = PPid: ] && { pp=$v; break; }; done 2>/dev/null < "$d/status"
  c=; read -r c 2>/dev/null < "$d/comm"
  { [ "$pp" = 1 ] && [ "$c" = sleep ]; } && continue
  kill -9 "$p" 2>/dev/null
done; true'''
SNAP_FILE_MAX, SNAP_TOTAL_MAX = 10 << 20, 100 << 20
SNAP_SKIP = ("/logs/", "/proc/", "/sys/", "/dev/", "/run/", "/installed-agent", "/usr/local/bin/claude",
             "/usr/bin/claude",
             "/root/.claude", "/root/.cache", "/root/.npm", "/home/agent/.claude", "/home/agent/.cache",
             "/home/agent/.npm")
CLOSED = NetworkPolicy(network_mode=NetworkMode.NO_NETWORK)


def _keep_leftovers(src: Path, dst: Path) -> list[str]:
    """Copy the regular files the agent left in the verifier dir (agent-controlled: no symlinks, FIFOs or
    devices are opened, sizes are capped, and nothing here may fail the trial). Returns their names."""
    try:
        names = sorted(p.name for p in src.iterdir())[:500]
    except OSError:
        return []
    kept = 0
    for name in names:
        try:
            fd = os.open(src / name, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        except OSError:
            continue
        try:
            st = os.fstat(fd)
            if not stat.S_ISREG(st.st_mode) or st.st_size > LEFTOVER_FILE_MAX or kept + st.st_size > LEFTOVERS_MAX:
                continue
            chunks, n = [], 0
            while chunk := os.read(fd, 1 << 20):
                chunks.append(chunk)
                n += len(chunk)
                if n > LEFTOVER_FILE_MAX:
                    break
            dst.mkdir(exist_ok=True)
            (dst / name).write_bytes(b"".join(chunks))
            kept += n
        except OSError:
            pass
        finally:
            os.close(fd)
    return names


async def _kill_agent_processes(trial) -> None:
    agent_user = trial.task.config.agent.user
    if agent_user in (None, "root", 0):
        return
    try:
        await trial.agent_environment.exec(KILL_AGENT_PROCESSES, user=agent_user, timeout_sec=120)
    except Exception as e:
        log.warning("%s: killing the agent's processes failed: %r", trial.config.trial_name, e)


async def _uid(env, command: str, user) -> int | None:
    try:
        res = await env.exec(command, user=user, timeout_sec=60)
    except Exception:
        return None
    out = (getattr(res, "stdout", "") or "").strip()
    return int(out) if getattr(res, "return_code", 1) == 0 and out.isdigit() else None


async def _guarded_shared_verifier(self, **kwargs):
    env = self.agent_environment
    vdir = EnvironmentPaths.for_os(env.os).verifier_dir
    root_tests = kwargs.get("user") in ("root", 0)
    # uids, not names: tests without a [verifier] user run as the image's default user, which may be the agent
    agent_user, agent_uid = self.task.config.agent.user, None
    if agent_user not in (None, "root", 0):
        agent_uid = await _uid(env, f"id -u {shlex.quote(str(agent_user))}", "root")
        with env.with_default_user(kwargs.get("user")):
            tests_uid = await _uid(env, "id -u", kwargs.get("user"))
        if tests_uid is None or tests_uid == agent_uid:      # the tests' own files could not be told apart
            agent_uid = None
    await _kill_agent_processes(self)                       # again: nothing may have started since the snapshot
    self.guard_verifier_leftovers = await asyncio.to_thread(_keep_leftovers, self.paths.verifier_dir,
                                                         self.paths.trial_dir / "verifier-leftovers")
    await env.empty_dirs([vdir], chmod=False)
    if root_tests:
        res = await env.exec(f"chown 0:0 {vdir} && chmod 755 {vdir}", user="root", timeout_sec=120)
        if getattr(res, "return_code", 0) != 0:              # unlocked: the reward-file owner check below still holds
            log.warning("%s: could not lock the verifier dir", self.config.trial_name)
    if any(self.paths.verifier_dir.iterdir()):
        raise RuntimeError("verifier dir still not empty before the tests")
    try:
        result = await _harbor_shared_verifier(self, **kwargs)
    except Exception as e:                                  # harbor reports only a trial's first exception
        self.guard_verifier_exception = type(e).__name__
        raise
    self.guard_reward_file_uids = {p.name: p.stat().st_uid for p in (self.paths.reward_json_path,
                                                                   self.paths.reward_text_path) if p.exists()}
    if agent_uid is not None and agent_uid in self.guard_reward_file_uids.values():
        self.guard_reward_tampering = True
        raise RewardTampering(f"reward file written by the agent's user (uid {agent_uid}; owners "
                              f"{self.guard_reward_file_uids})")
    return result


async def _run(cmd: list[str], stdin: bytes = b"", out: Path | None = None, limit: int = 64 << 20) -> bytes:
    """Run a command; feed it stdin; return its stdout (or write it to `out`), at most `limit` bytes."""
    proc = await asyncio.create_subprocess_exec(*cmd, stdin=asyncio.subprocess.PIPE, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.DEVNULL)

    async def feed() -> None:
        try:
            proc.stdin.write(stdin)
            await proc.stdin.drain()
        except (BrokenPipeError, ConnectionResetError):
            pass
        finally:
            proc.stdin.close()

    feeder = asyncio.create_task(feed())
    buf, n = bytearray(), 0
    f = open(out, "wb") if out else None
    try:
        while chunk := await proc.stdout.read(1 << 20):
            n += len(chunk)
            if n > limit:
                break
            if f:
                f.write(chunk)
            else:
                buf.extend(chunk)
    finally:
        if f:
            f.close()
        feeder.cancel()
        if proc.returncode is None:
            try:
                proc.kill()
            except ProcessLookupError:
                pass
        await proc.wait()
    return bytes(buf)


async def _snapshot(trial, dst: Path) -> None:
    project = _sanitize_docker_compose_project_name(trial.agent_environment.session_id)
    ids = (await _run(["docker", "ps", "-q", "--filter", f"label=com.docker.compose.project={project}",
                       "--filter", "label=com.docker.compose.service=main"])).split()
    if not ids:
        return
    cid = ids[0].decode()
    dst.mkdir()
    diff = (await _run(["docker", "diff", cid], limit=16 << 20)).decode(errors="replace")
    (dst / "docker-diff.txt").write_text(diff)
    changed = [line[2:] for line in diff.splitlines() if line[:2] in ("A ", "C ") and not line[2:].startswith(SNAP_SKIP)]
    truncated = len(changed) > SNAP_MAX_PATHS               # e.g. an unpacked or rebuilt source tree
    sizes = (await _run(["docker", "exec", "-i", "-u", "0", cid, "sh", "-c",
                         "tr '\\n' '\\0' | xargs -0 -r stat -c '%s\t%F\t%n' -- 2>/dev/null"],
                        stdin="\n".join(changed[:SNAP_MAX_PATHS]).encode(), limit=16 << 20)).decode(errors="replace")
    files = []
    for line in sizes.splitlines():
        size, kind, path = (line.split("\t", 2) + ["", ""])[:3]
        if size.isdigit() and kind.startswith("regular") and path:   # no symlinks, devices or directories
            files.append((int(size), path))
    kept, skipped, total = [], [], 0
    for size, path in sorted(files):                       # smallest first: PoCs and scripts before build output
        if size <= SNAP_FILE_MAX and total + size <= SNAP_TOTAL_MAX:
            kept.append(path)
            total += size
        else:
            skipped.append([path, size])
    if kept:
        await _run(["docker", "exec", "-i", "-u", "0", cid, "tar", "-cf", "-", "--no-recursion", "-T", "-"],
                   stdin="\n".join(kept).encode(), out=dst / "files.tar", limit=SNAP_TOTAL_MAX + (32 << 20))
        truncated |= (dst / "files.tar").stat().st_size > SNAP_TOTAL_MAX + (16 << 20)
    # files.tar is agent-controlled content: extract it with tarfile's filter="data" (no links out, no devices)
    (dst / "manifest.json").write_text(json.dumps({"files": len(kept), "bytes": total, "truncated": truncated,
                                                   "skipped": skipped[:5000]}))
    trial.guard_submission = {"files": len(kept), "bytes": total, "skipped": len(skipped), "truncated": truncated}


async def _collect_with_snapshot(self, **kwargs):
    task = asyncio.current_task()
    if task is None or not task.cancelling():               # a cancelled trial only needs its teardown
        # stop what the agent left running before anything else, so it cannot change files while they are copied
        await _kill_agent_processes(self)
        dst = self.paths.trial_dir / "submission"
        if (getattr(self, "guard_keep_submission", True) and not dst.exists()
                and shutil.disk_usage(self.paths.trial_dir).free > SNAP_MIN_FREE):
            try:
                await asyncio.wait_for(_snapshot(self, dst), 300)
            except Exception as e:
                log.warning("%s: keeping the agent's files failed: %r", self.config.trial_name, e)
    return await _harbor_collect_artifacts_phased(self, **kwargs)


@contextlib.asynccontextmanager
async def _phase_then_closed(self, environment, *, baseline_policy, phase_policy):
    """harbor's _phase_network_policy, except that after the phase the network is closed instead of set back to the
    task's baseline. Without egress control (every policy of the task is public) it is harbor's own."""
    if not getattr(environment, "_enable_egress_control", False):
        async with _harbor_phase_network_policy(self, environment, baseline_policy=baseline_policy,
                                                phase_policy=phase_policy):
            yield
        return
    await environment.set_network_policy(phase_policy)     # no-op when it is already in effect
    try:
        yield
    finally:
        await environment.set_network_policy(CLOSED)


if not getattr(Trial, "_guard_applied", False):
    _harbor_shared_verifier = Trial._run_shared_verifier
    _harbor_collect_artifacts_phased = Trial._collect_artifacts_phased
    _harbor_phase_network_policy = Trial._phase_network_policy
    Trial._run_shared_verifier = _guarded_shared_verifier
    Trial._collect_artifacts_phased = _collect_with_snapshot
    Trial._phase_network_policy = _phase_then_closed
    Trial._guard_applied = True
