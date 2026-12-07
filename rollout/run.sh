#!/usr/bin/env bash
# Runs the rollout prepared by run_setup.sh (best inside tmux; no sudo): starts the teacher proxy (one listener per
# upstream) and a trial service of its own (own port and trials dir), checks from a throwaway container that only the
# proxy ports are open on the proxy address, runs the tasks through the proxy with bench.py, then stops what it started.
#
# Required:  RUN=<name>  WORK_DIR=<dir, as given to run_setup.sh>  HARBOR_VENV=<venv with harbor installed>
#            UPSTREAMS=<url>,... (as given to run_setup.sh)
# Optional:  CC_BINARY=<local Claude Code binary, glibc build, uploaded into each sandbox; CC_BINARY_MUSL=<musl build>
#            for Alpine-based images; without them harbor installs Claude Code from the network>
#            ATTEMPTS=3  PASSES=1  RESUME=1 (continue a run that has results.jsonl)  TS_PORT=18341  PROXY_BASE=18480
#            PROXY_ADDR=10.255.18.1  SUF=<suffix for the tmux session names>  PROXY_PYTHON=python3  KVM_GID=<gid>
#            DISK_PATH=<path on the disk that holds docker's data; default WORK_DIR>  MIN_FREE_GB=150
#            WAIT_IMAGES_HOURS=24  TRIAL_TIMEOUT_SEC=93600 (must exceed AGENT_TIMEOUT plus grading)
#            EXTRA_PORTS="<port> ..." (host services that must be closed to sandboxes; checked with port 22)
#            AGENT=claude-code|oracle|nop (oracle / nop: harbor's reference-solution / do-nothing agent instead of
#            Claude Code: no proxy, no model servers, no address check; the trial service and grading are the same)
#            UPSTREAM_KEY=<file>  TRIAL_TOKEN_SECRET=<file>  (defaults under $WORK_DIR/secrets/)
#   RUN=<name> WORK_DIR=... HARBOR_VENV=... UPSTREAMS=... CC_BINARY=... bash run.sh
set -euo pipefail
HERE=$(cd "$(dirname "$0")" && pwd)
LAMPREY_HOME=${LAMPREY_HOME:-$(dirname "$HERE")}
WORK_DIR=${WORK_DIR:?set WORK_DIR to the directory that holds runs/ and secrets/}
HARBOR_VENV=${HARBOR_VENV:?set HARBOR_VENV to a venv with harbor installed}
RUN=${RUN:?set RUN to the run name}
ATTEMPTS=${ATTEMPTS:-3}
PASSES=${PASSES:-1}
R=$WORK_DIR/runs/$RUN
ADDR=${PROXY_ADDR:-10.255.18.1}
TS_PORT=${TS_PORT:-18341}
PROXY_BASE=${PROXY_BASE:-18480}
SUF=${SUF:-}
UPSTREAMS=${UPSTREAMS:?set UPSTREAMS to the model server base URLs, comma separated}
UPSTREAM_KEY=${UPSTREAM_KEY:-$WORK_DIR/secrets/upstream.key}
TRIAL_TOKEN_SECRET=${TRIAL_TOKEN_SECRET:-$WORK_DIR/secrets/trial-token.secret}
PROXY_PYTHON=${PROXY_PYTHON:-python3}
AGENT=${AGENT:-claude-code}
DISK_PATH=${DISK_PATH:-$WORK_DIR}
MIN_FREE_GB=${MIN_FREE_GB:-150}
WAIT_IMAGES_HOURS=${WAIT_IMAGES_HOURS:-24}           # bench runs tasks whose images are there and waits this long for the rest
TRIAL_TIMEOUT_SEC=${TRIAL_TIMEOUT_SEC:-93600}
EXTRA_PORTS=${EXTRA_PORTS:-}
case $AGENT in claude-code|oracle|nop) ;; *) echo "AGENT must be claude-code, oracle or nop" >&2; exit 1 ;; esac
SERVERS=$UPSTREAMS; PPORTS=""; PROXIES=""; i=0
for u in ${UPSTREAMS//,/ }; do
  p=$((PROXY_BASE + i)); PPORTS="$PPORTS $p"; PROXIES="${PROXIES:+$PROXIES,}$u=http://$ADDR:$p"; i=$((i + 1))
done
PPORTS=${PPORTS# }
test -f "$R/tasks.jsonl" && test -f "$R/proxy.json" && test -f "$R/live.json"
if [ "${RESUME:-0}" = 1 ]; then
  test -s "$R/results.jsonl"
  if [ -e "$R/DONE" ]; then mv "$R/DONE" "$R/DONE.before-resume"; fi
else
  test ! -e "$R/results.jsonl"
fi
python3 -I -c 'import json, sys; l = json.load(open(sys.argv[1]))["listeners"]; got = [(x["listen"].split(":")[1], x["upstream"]) for x in l]
want = list(zip(sys.argv[2].split(), sys.argv[3].split(","))); assert got == want, f"proxy.json listeners {got} != {want}"' "$R/proxy.json" "$PPORTS" "$UPSTREAMS"
if [ "$AGENT" = claude-code ]; then
  ip -4 -o addr show dev lo | grep -q " $ADDR/32 "      # the proxy address, see proxy/deploy/proxy_address.sh
  for p in $PPORTS; do
    if curl -sf -m 3 "http://$ADDR:$p/health" > /dev/null; then echo "proxy port $p already answers" >&2; exit 1; fi
  done
fi
if curl -sf -m 3 "http://127.0.0.1:$TS_PORT/health" > /dev/null; then echo "trial service port $TS_PORT already answers" >&2; exit 1; fi
for s in "lamprey-proxy$SUF" "lamprey-svc$SUF"; do
  if tmux has-session -t "=$s" 2> /dev/null; then echo "tmux session $s exists" >&2; exit 1; fi
done
concurrency=$(python3 -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["max_concurrent_trials"])' "$R/live.json")

stop() {
  tmux kill-session -t "=lamprey-svc$SUF" 2> /dev/null || true
  tmux kill-session -t "=lamprey-proxy$SUF" 2> /dev/null || true
}
trap stop EXIT
wait_up() {
  for _ in $(seq 60); do curl -sf -m 2 "$1" > /dev/null && return 0; sleep 2; done
  echo "not up: $1" >&2
  return 1
}

if [ "$AGENT" = claude-code ]; then
for s in ${SERVERS//,/ }; do curl -sf -m 10 "$s/health" > /dev/null; done

# 1) proxy, then the network check: the proxy ports open, sshd and EXTRA_PORTS refused on the proxy address
tmux new -d -s "lamprey-proxy$SUF" "cd $LAMPREY_HOME/proxy && $PROXY_PYTHON -m teacher_proxy --config $R/proxy.json >> $R/logs/proxy.log 2>&1"
for p in $PPORTS; do wait_up "http://$ADDR:$p/health"; done
image=$(python3 -I -c 'import json, sys; print(json.loads(open(sys.argv[1]).readline())["metadata"]["docker_image"])' "$R/tasks.jsonl")
ADDR=$ADDR PORTS="$PPORTS" EXTRA_PORTS="$EXTRA_PORTS" bash "$LAMPREY_HOME/proxy/deploy/proxy_address.sh" check "$image" | tee "$R/logs/address-check.log"
for p in $PPORTS; do grep -q "$ADDR:$p open" "$R/logs/address-check.log"; done
for p in 22 $EXTRA_PORTS; do grep -q "$ADDR:$p refused" "$R/logs/address-check.log"; done
fi

# 2) a trial service of its own
KVM_ARGS=""; if [ -n "${KVM_GID:-}" ]; then KVM_ARGS="--kvm-gid $KVM_GID"; fi
tmux new -d -s "lamprey-svc$SUF" "CC_BINARY=${CC_BINARY:-} CC_BINARY_MUSL=${CC_BINARY_MUSL:-} PYTHONPATH=$HERE $HARBOR_VENV/bin/python $HERE/trial_service.py --port $TS_PORT --trials-dir $R/trials --live $R/live.json $KVM_ARGS >> $R/logs/trial_service.log 2>&1"
wait_up "http://127.0.0.1:$TS_PORT/health"

# 3) the tasks through the proxy: each agent gets http://$ADDR:<port>/t/<trial> and a trial token, not the model key
set +e
if [ "$AGENT" = claude-code ]; then
  AGENT_ARGS=(--servers "$SERVERS" --key-file "$UPSTREAM_KEY")
else
  AGENT_ARGS=(--agent "$AGENT")
fi
BENCH_PROXY="$PROXIES" BENCH_TRIAL_TOKEN_SECRET="$TRIAL_TOKEN_SECRET" \
  "$HARBOR_VENV/bin/python" "$HERE/bench.py" "$R/tasks.jsonl" "$R/results.jsonl" \
  "${AGENT_ARGS[@]}" --passes "$PASSES" --concurrency "$concurrency" --attempts "$ATTEMPTS" \
  --trial-timeout-sec "$TRIAL_TIMEOUT_SEC" --wait-images-hours "$WAIT_IMAGES_HOURS" --trial-service "http://127.0.0.1:$TS_PORT" \
  --disk-path "$DISK_PATH" --min-free-gb "$MIN_FREE_GB" >> "$R/logs/bench.log" 2>&1
echo "bench exited $?" > "$R/DONE"
