#!/usr/bin/env bash
# Prepares one rollout run under $WORK_DIR/runs/$RUN: tasks.jsonl, proxy.json (one listener per upstream model server)
# and live.json (settings read by the trial service for every trial). Run it once per run, before run.sh.
# The student is reached through the teacher proxy (trial tokens, no model key in the container). With TEACHER=on
# the proxy lets the teacher model review the main agent every REVIEW_EVERY turns. Never prints a key.
#
# Required:  RUN=<name>  TEACHER=on|off  WORK_DIR=<dir>  TASKS_FILE=<tasks.jsonl>  UPSTREAMS=<url>,<url>,...
#            (UPSTREAMS: one vLLM server base URL per entry, e.g. http://127.0.0.1:8000,http://127.0.0.1:8001)
# Secrets (files, mode 600):  $WORK_DIR/secrets/trial-token.secret  (any random string; TRIAL_TOKEN_SECRET overrides)
#            $WORK_DIR/secrets/upstream.key  (the model servers' API key; UPSTREAM_KEY overrides)
# With TEACHER=on also required: TEACHER_URL (base URL of the teacher API), TEACHER_MODEL, TEACHER_KEY_FILE,
#            TEACHER_CONCURRENCY (teacher calls at once)
# Optional:  TASKS="<instance id> ..." (a subset of TASKS_FILE)  CONCURRENCY=16  MAX_TURNS=<cap on the agent's turns; default none>
#            AGENT_TIMEOUT=86400  PROXY_ADDR=10.255.18.1  PROXY_BASE=18480  AGENT_IMPORT=agent:ClaudeCodeAgent
#            AGENT_MODEL_NAME=student  PROXY_PYTHON=python3  REVIEW_EVERY=10  TEACHER_API=anthropic|openai
#            TEACHER_VIEW=full|compact  TRANSCRIPT_MAX_CHARS=1200000  TEACHER_MAX_TOKENS=128000
#            TEACHER_TIMEOUT=600  HOLD_DEADLINE=1600  REVIEW_RESERVE=1000
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LAMPREY_HOME=${LAMPREY_HOME:-$(dirname "$HERE")}
WORK_DIR=${WORK_DIR:?set WORK_DIR to the directory that holds runs/ and secrets/}
RUN=${RUN:?set RUN to the run name}
TEACHER=${TEACHER:?set TEACHER to on or off}
case $TEACHER in on|off) ;; *) echo "TEACHER must be on or off" >&2; exit 1 ;; esac
TASKS_FILE=${TASKS_FILE:?set TASKS_FILE to a tasks.jsonl}
TASKS=${TASKS:-}
UPSTREAMS=${UPSTREAMS:?set UPSTREAMS to the model server base URLs, comma separated}
UPSTREAM_KEY=${UPSTREAM_KEY:-$WORK_DIR/secrets/upstream.key}
TRIAL_TOKEN_SECRET=${TRIAL_TOKEN_SECRET:-$WORK_DIR/secrets/trial-token.secret}
CONCURRENCY=${CONCURRENCY:-16}
MAX_TURNS=${MAX_TURNS:-}
AGENT_TIMEOUT=${AGENT_TIMEOUT:-86400}
PROXY_ADDR=${PROXY_ADDR:-10.255.18.1}      # a dedicated address on the host, see proxy/deploy/proxy_address.sh
PROXY_BASE=${PROXY_BASE:-18480}
AGENT_IMPORT=${AGENT_IMPORT:-agent:ClaudeCodeAgent}
AGENT_MODEL_NAME=${AGENT_MODEL_NAME:-student}
PROXY_PYTHON=${PROXY_PYTHON:-python3}
REVIEW_EVERY=${REVIEW_EVERY:-10}
TEACHER_VIEW=${TEACHER_VIEW:-full}
TRANSCRIPT_MAX_CHARS=${TRANSCRIPT_MAX_CHARS:-1200000}
TEACHER_API=${TEACHER_API:-anthropic}
TEACHER_URL=${TEACHER_URL:-}
TEACHER_MODEL=${TEACHER_MODEL:-}
TEACHER_KEY_FILE=${TEACHER_KEY_FILE:-}
TEACHER_MAX_TOKENS=${TEACHER_MAX_TOKENS:-128000}
TEACHER_TIMEOUT=${TEACHER_TIMEOUT:-600}
HOLD_DEADLINE=${HOLD_DEADLINE:-1600}
REVIEW_RESERVE=${REVIEW_RESERVE:-1000}
TEACHER_CONCURRENCY=${TEACHER_CONCURRENCY:-}
if [ "$TEACHER" = on ]; then
  for v in TEACHER_URL TEACHER_MODEL TEACHER_KEY_FILE TEACHER_CONCURRENCY; do
    if [ -z "${!v}" ]; then echo "TEACHER=on needs $v" >&2; exit 1; fi
  done
  test -s "$TEACHER_KEY_FILE"
fi
R=$WORK_DIR/runs/$RUN
umask 077
test -s "$TRIAL_TOKEN_SECRET" && test -s "$UPSTREAM_KEY"
if [ -e "$R/results.jsonl" ]; then echo "$R already has results; pick a new RUN name" >&2; exit 1; fi
test -f "$HERE/${AGENT_IMPORT%%:*}.py"
mkdir -p "$R/logs"

# tasks: all of TASKS_FILE, or the ones named in TASKS
python3 -I - "$TASKS_FILE" "$R/tasks.jsonl" "$TASKS" <<'PY'
import json, sys
src, out, want = sys.argv[1], sys.argv[2], sys.argv[3].split()
rows = [json.loads(line) for line in open(src) if line.strip()]
if want:
    rows = [r for r in rows if r["metadata"]["instance_id"] in want]
    assert len(rows) == len(want), "a task in TASKS is not in TASKS_FILE"
open(out, "w").write("".join(json.dumps(r) + "\n" for r in rows))
print(f"{len(rows)} tasks")
PY

# configs
python3 -I - "$R" "$TEACHER" "$CONCURRENCY" "$MAX_TURNS" "$AGENT_TIMEOUT" "$PROXY_ADDR" "$PROXY_BASE" \
  "$UPSTREAMS" "$UPSTREAM_KEY" "$TRIAL_TOKEN_SECRET" "$REVIEW_EVERY" "$TEACHER_VIEW" "$TRANSCRIPT_MAX_CHARS" \
  "$TEACHER_URL" "$TEACHER_MODEL" "$TEACHER_API" "$TEACHER_KEY_FILE" "$TEACHER_MAX_TOKENS" "$TEACHER_TIMEOUT" \
  "$HOLD_DEADLINE" "$REVIEW_RESERVE" "${TEACHER_CONCURRENCY:-0}" "$AGENT_IMPORT" "$AGENT_MODEL_NAME" <<'PY'
import json, sys
(r, teacher, concurrency, max_turns, agent_timeout, addr, proxy_base, upstreams, upstream_key, token_secret,
 review_every, tview, transcript_max, turl, tmodel, tapi, tkey, tmax, ttimeout, hold_deadline, review_reserve, tconc,
 agent_import, model_name) = sys.argv[1:25]
listeners = [{"listen": f"{addr}:{int(proxy_base) + i}", "upstream": u} for i, u in enumerate(upstreams.split(","))]
proxy = {"listeners": listeners, "log_dir": f"{r}/proxy-logs", "mode": teacher, "review_every": int(review_every),
         "regen": "continue", "keepalive_s": 5, "hold_deadline_s": float(hold_deadline),
         "review_reserve_s": float(review_reserve),
         "auth": {"secret_file": token_secret, "upstream_key_file": upstream_key}}
if teacher == "on":
    proxy["teacher"] = {"url": turl, "model": tmodel, "api": tapi, "key_file": tkey, "timeout_s": float(ttimeout),
                        "max_tokens": int(tmax), "temperature": None, "concurrency": int(tconc), "view": tview,
                        "transcript_max_chars": int(transcript_max)}
json.dump(proxy, open(f"{r}/proxy.json", "w"), indent=1)
kwargs = {"max_turns": int(max_turns)} if max_turns else {}
json.dump({"agent_timeout_sec": int(agent_timeout), "max_concurrent_trials": int(concurrency), "agent_env": {},
           "agent_import_path": agent_import, "agent_kwargs": kwargs, "model_name": model_name,
           "keep_submissions": True, "unprivileged_kvm": True}, open(f"{r}/live.json", "w"))
print(f"configs written: teacher {teacher}{' ' + tmodel + ' x' + tconc + ', review every ' + review_every if teacher == 'on' else ''}; "
      f"agent {agent_import}; agent kwargs {kwargs}; at most {concurrency} trials at once; "
      f"proxy {[l['listen'] for l in listeners]} -> {upstreams}")
PY
cd "$LAMPREY_HOME/proxy"
"$PROXY_PYTHON" -c "from teacher_proxy import config; c = config.load('$R/proxy.json'); print('proxy config ok:', c.mode, 'listeners', len(c.listeners), 'teacher', (c.teacher.model, c.teacher.concurrency) if c.teacher else None)"
echo "setup done: $R"
