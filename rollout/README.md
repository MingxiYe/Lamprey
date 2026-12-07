# rollout

A minimal runner for teacher-in-the-loop rollouts. A student model served by vLLM runs as a Claude Code agent on
sandboxed tasks (harbor framework: a task is an instruction, a Docker environment and a grader). The teacher proxy
(`../proxy`) sits on the model API path. It passes calls through and, every N main-agent turns, lets a teacher model
review the trajectory and inject a short reflection into the student's thinking. This directory runs such rollouts in
batch and collects the results.

## Files

| File | What it does |
|---|---|
| `run_setup.sh` | Prepares one run under `$WORK_DIR/runs/$RUN`: `tasks.jsonl` (the task list), `proxy.json` (one proxy listener per upstream model server, teacher settings) and `live.json` (agent class, agent kwargs, timeouts, trials at once). Validates the proxy config. |
| `run.sh` | Starts the proxy and a trial service in tmux, checks from a throwaway container that sandboxes reach only the proxy ports, runs `bench.py`, and stops what it started. `RESUME=1` continues an earlier run. |
| `bench.py` | Batch runner. Runs every task `--passes` times through the trial service, spreads trials over the model servers, retries infrastructure failures (`--attempts`), waits for missing task images, pauses on low disk or many failures, and appends one line per final result to `results.jsonl`. `--summary` prints the numbers so far. |
| `trial_service.py` | HTTP service (`POST /trial`, `GET /health`, `GET /phase`) that runs one harbor trial per request and returns reward, exception, stop reason and step count. Reads `live.json` for every trial, so time limit, concurrency, agent class and agent env can change during a run. Adds a process limit to every task container. |
| `harbor_guard.py` | Patches harbor's `Trial` on import: locks and empties the verifier directory before the tests (a reward file written by the agent scores 0), snapshots the files the agent left in the container to `<trial>/submission/`, and keeps the sandbox network closed between phases. |
| `agent.py` | `ClaudeCodeAgent`: the Claude Code agent with a fixed environment (context window 262,144, auto-compaction at 70 %, 65,536 output tokens, 15 retries, stream idle timeout, disabled tools), an optional install of a pinned local Claude Code binary (no network in the sandbox), and a step that relinks stale pre-installed `claude` binaries to the installed one. It subclasses harbor's `ClaudeCode`; harbor's `max_turns` option is available as an agent kwarg. |

## External dependencies

- **harbor** (task, trial and container framework). Used with 0.26; `harbor_guard.py` and `trial_service.py` patch
  harbor internals (`Trial._run_shared_verifier`, `_collect_artifacts_phased`, `_phase_network_policy`) and need
  re-checking when you change the version. Run the trial service and `bench.py` with the Python of a venv that has harbor.
- **vLLM**: serves the student with an Anthropic-compatible `/v1/messages` endpoint and a `/health` route, one server
  per entry in `UPSTREAMS`.
- **Claude Code**: either installed by harbor from the network, or a local binary file (`CC_BINARY`, optionally
  `CC_BINARY_MUSL` for Alpine images; `CC_VERSION` to check the version) that is uploaded into each sandbox.
- Host tools: docker, tmux, curl, iproute2, and Python 3.11 or newer.
- The teacher proxy in `../proxy` and its address script `../proxy/deploy/proxy_address.sh` (needs sudo once, to add a
  loopback address and firewall rules).

## Configuration

Everything machine-specific is an environment variable. The full list with defaults is in the header of each script.

| Variable | Used by | Meaning |
|---|---|---|
| `WORK_DIR` | both scripts | Directory that holds `runs/<RUN>/` and `secrets/`. |
| `RUN`, `TEACHER` | both scripts | Run name; `on` or `off` (teacher reviews or plain pass-through). |
| `TASKS_FILE`, `TASKS` | setup | Task list (JSONL); optional subset by instance id. |
| `UPSTREAMS` | both scripts | Comma-separated vLLM base URLs, e.g. `http://127.0.0.1:8000,http://127.0.0.1:8001`. |
| `UPSTREAM_KEY`, `TRIAL_TOKEN_SECRET` | both scripts | Secret files; default `$WORK_DIR/secrets/upstream.key` and `trial-token.secret`. |
| `TEACHER_URL`, `TEACHER_MODEL`, `TEACHER_KEY_FILE`, `TEACHER_CONCURRENCY` | setup, with `TEACHER=on` | Teacher API endpoint, model, key file, parallel teacher calls. |
| `PROXY_ADDR` (default `10.255.18.1`), `PROXY_BASE` | both scripts | Dedicated proxy address and first listener port. |
| `HARBOR_VENV` | run | venv with harbor. |
| `CC_BINARY`, `CC_BINARY_MUSL`, `CC_VERSION` | run, `agent.py` | Optional local Claude Code binary and the version it must report. |
| `MAX_TURNS` | setup | Optional cap on the agent's turns (harbor `max_turns`). |
| `DISK_PATH`, `MIN_FREE_GB`, `KVM_GID`, `EXTRA_PORTS` | run | Disk to watch, `/dev/kvm` group id, host ports that sandboxes must not reach. |
| `ROLLOUT_PIDS_LIMIT` | trial service | Process limit per task container (default 8192). |

Each line of the task list is a JSON object whose `metadata` has `instance_id`, `task_dir` (a harbor task directory with
`task.toml`, `environment/`, `tests/`), `docker_image` (the image the task runs, checked before each trial) and an
optional `split`.

## Minimal walkthrough: a batch with the teacher proxy

```bash
# 0. once: the proxy address and firewall rules (see ../proxy/deploy/proxy_address.sh)
sudo env PORTS="18480 18481" bash ../proxy/deploy/proxy_address.sh apply

# 1. start vLLM servers (one per GPU group) and put their key and a random token secret in files
export WORK_DIR=$HOME/lamprey-work
mkdir -p $WORK_DIR/secrets && umask 077
echo "<vllm api key>" > $WORK_DIR/secrets/upstream.key
head -c 32 /dev/urandom | base64 > $WORK_DIR/secrets/trial-token.secret
echo "<teacher api key>" > $WORK_DIR/secrets/teacher.key

# 2. prepare the run
export RUN=demo UPSTREAMS=http://127.0.0.1:8000,http://127.0.0.1:8001
RUN=$RUN TEACHER=on TASKS_FILE=$PWD/tasks.jsonl \
TEACHER_URL=https://teacher.example/api TEACHER_MODEL=<teacher model> \
TEACHER_KEY_FILE=$WORK_DIR/secrets/teacher.key TEACHER_CONCURRENCY=8 \
  bash run_setup.sh

# 3. run it (inside tmux; takes as long as the tasks take)
HARBOR_VENV=$HOME/venv-harbor CC_BINARY=$HOME/bin/claude \
  bash run.sh

# 4. results
python3 -I bench.py $WORK_DIR/runs/$RUN/tasks.jsonl $WORK_DIR/runs/$RUN/results.jsonl --summary
# per-trial logs: $WORK_DIR/runs/$RUN/trials/<trial>/ ; proxy logs: $WORK_DIR/runs/$RUN/proxy-logs/
```

Set `TEACHER=off` for a baseline run through the same proxy without reviews. `AGENT=oracle` or `AGENT=nop` runs
harbor's reference solution or a do-nothing agent to check that every task grades correctly (no proxy or model needed,
but `run.sh` still wants `UPSTREAMS` and `run_setup.sh` the secret files). To continue an interrupted run, start
`run.sh` again with `RESUME=1`; pairs with a valid result are skipped.

## Notes

- Rewards come from the task's own grader; a reward file written by the agent counts as tampering and scores 0.
- Results are one line per (task, pass) in `results.jsonl`; `valid: false` marks an infrastructure failure after all
  attempts, not a model failure.
- Scan trial directories for credentials before sharing them. The container only holds a per-trial token, but the
  agent's own files can contain anything it wrote.
