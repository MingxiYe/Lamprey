#!/usr/bin/env bash
# Supervised fine-tuning of a Megatron-format model inside a slime container, on precomputed samples
# ({"input_ids", "spans": [[start, end, weight, kind]]}) with span weights and a chunked output layer
# (compact_loss.py). No SGLang (--debug-train-only), no reference model, no KL, no advantage pass, no reward
# normalization: all samples of an optimizer step share one rollout_id, which gives the loss its per-step denominator.
# The host side (container runtime, GPUs, mounts) is the caller's; train-27b.sbatch.example shows one way.
#
# Required env: RUN (fresh absolute dir), MODEL (HF snapshot dir), MODEL_ARGS (slime scripts/models/*.sh for the
#               architecture), PROMPT_DATA (make_prompts.py / plan_steps.py output), SFT_DATA_ROOT (the sample paths
#               in PROMPT_DATA are relative to it), NUM_GPUS, LR (no default)
# Optional env: BATCH NUM_STEPS TP PP DECODER_LAST_LAYERS MAX_TOKENS_PER_GPU DYNAMIC MIN_LR WARMUP CLIP_GRAD
#               WEIGHT_DECAY ADAM_BETA2 MEGATRON_ATTN OPT_OFFLOAD PRECISION (fp16|bf16) LOSS_SCALE SAVE_HF SAVE_INTERVAL SHUFFLE LOAD RESUME
#               SLIME_ROOT MEGATRON_ROOT RAY_PORT RAY_DASH SYS_LOG_INTERVAL EXTRA_ARGS SFT_CHUNK_ROWS
# Every value is written to $RUN/logs/config-<time>.txt.
set -euo pipefail
fail() { echo "sft train.sh: $*" >&2; exit 1; }

RUN=${RUN:?}; MODEL=${MODEL:?}; MODEL_ARGS=${MODEL_ARGS:?}; PROMPT_DATA=${PROMPT_DATA:?}; NUM_GPUS=${NUM_GPUS:?}
export SFT_DATA_ROOT=${SFT_DATA_ROOT:?}
TRAIN_DIR=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
SLIME_ROOT=${SLIME_ROOT:-/root/slime}; MEGATRON_ROOT=${MEGATRON_ROOT:-/root/Megatron-LM}

BATCH=${BATCH:-8}                          # samples per optimizer step (one step per "rollout")
NUM_STEPS=${NUM_STEPS:-2}                  # optimizer steps (epochs * samples / BATCH for a full run)
TP=${TP:-1}; PP=${PP:-1}; DECODER_LAST_LAYERS=${DECODER_LAST_LAYERS:-}
MAX_TOKENS_PER_GPU=${MAX_TOKENS_PER_GPU:-262144}
DYNAMIC=${DYNAMIC:-0}   # 0: one sample per micro-batch, in the prompt file's order (plan_steps.py keeps
                        # consecutive long samples apart for the first pipeline stage); 1: pack up to MAX_TOKENS_PER_GPU
LR=${LR:?set LR (no default)}; MIN_LR=${MIN_LR:-0}; WARMUP=${WARMUP:-0}
CLIP_GRAD=${CLIP_GRAD:-1.0}; WEIGHT_DECAY=${WEIGHT_DECAY:-0.1}; ADAM_BETA2=${ADAM_BETA2:-0.98}
MEGATRON_ATTN=${MEGATRON_ATTN:-flash}
OPT_OFFLOAD=${OPT_OFFLOAD:-0}
PRECISION=${PRECISION:-fp16}               # fp16 (fp32 master weights / Adam, GDN kernels in fp32) | bf16
LOSS_SCALE=${LOSS_SCALE:-0.0625}
SAVE_HF=${SAVE_HF:-1}; SAVE_INTERVAL=${SAVE_INTERVAL:-$NUM_STEPS}
SHUFFLE=${SHUFFLE:-1}
LOAD=${LOAD:-$MODEL}; RESUME=${RESUME:-0}
RAY_PORT=${RAY_PORT:-26491}; RAY_DASH=${RAY_DASH:-28377}
SYS_LOG_INTERVAL=${SYS_LOG_INTERVAL:-30}
EXTRA=(); [ -n "${EXTRA_ARGS:-}" ] && read -r -a EXTRA <<< "$EXTRA_ARGS"

[[ "$RUN" = /* && "$MODEL" = /* && "$PROMPT_DATA" = /* && "$SFT_DATA_ROOT" = /* ]] || fail "paths must be absolute"
[[ -s "$PROMPT_DATA" && -d "$MODEL" && -f "$MODEL_ARGS" ]] || fail "missing prompt data, model or model args"
if [ "$RESUME" != 1 ]; then
  compgen -G "$RUN/logs/config*.txt" > /dev/null && fail "$RUN already holds a run; use a fresh RUN (or RESUME=1)"
fi
STAMP=$(date +%Y%m%d-%H%M%S)
mkdir -p "$RUN/logs" "$RUN/tensorboard"
export PYTHONPATH="$SLIME_ROOT:$MEGATRON_ROOT:$TRAIN_DIR${PYTHONPATH:+:$PYTHONPATH}"
export CUDA_DEVICE_MAX_CONNECTIONS=1 PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false TENSORBOARD_DIR="$RUN/tensorboard"
export PRECISION

if [ -f "$TRAIN_DIR/sft/test_sft.py" ]; then
  ( cd "$TRAIN_DIR" && python3 -B -m unittest sft.test_sft ) > "$RUN/logs/cpu-tests.txt" 2>&1 \
    || fail "CPU tests failed, see $RUN/logs/cpu-tests.txt"
fi
# shellcheck source=/dev/null
source "$MODEL_ARGS"
SP=(); [ "$TP" -gt 1 ] && SP=(--sequence-parallel)
PIPE=(--pipeline-model-parallel-size "$PP")
[ -n "$DECODER_LAST_LAYERS" ] && PIPE+=(--decoder-last-pipeline-num-layers "$DECODER_LAST_LAYERS")
OPT=(); [ "$OPT_OFFLOAD" = 1 ] && OPT=(--optimizer-cpu-offload --optimizer-offload-fraction 1
                                       --overlap-cpu-optimizer-d2h-h2d --use-precision-aware-optimizer)
PREC=(); HOOKS=(--custom-megatron-init-path sft.init.init)
case "$PRECISION" in
  bf16) ;;
  fp16) PREC=(--fp16 --accumulate-allreduce-grads-in-fp32 --loss-scale "$LOSS_SCALE" --no-check-for-nan-in-loss-and-grad)
        export LAMPREY_GDN_FP32=1
        HOOKS+=(--custom-megatron-before-train-step-hook-path sft.fp16step.before_train_step) ;;
  *) fail "unknown PRECISION=$PRECISION" ;;
esac
SAVE=(); [ "$SAVE_HF" = 1 ] && SAVE=(--save "$RUN/checkpoints" --save-interval "$SAVE_INTERVAL"
                                    --save-hf "$RUN/hf/step_{rollout_id}" --no-save-optim --no-load-optim)
SHUF=(); [ "$SHUFFLE" = 1 ] && SHUF=(--rollout-shuffle)
BATCHING=(--micro-batch-size 1); [ "$DYNAMIC" = 1 ] && BATCHING+=(--use-dynamic-batch-size --max-tokens-per-gpu "$MAX_TOKENS_PER_GPU")
ARGS=(
  "${MODEL_ARGS[@]}"
  --hf-checkpoint "$MODEL" --load "$LOAD"
  --actor-num-nodes 1 --actor-num-gpus-per-node "$NUM_GPUS" --num-gpus-per-node "$NUM_GPUS"
  --debug-train-only
  --rollout-function-path sft.rollout.generate_rollout
  --prompt-data "$PROMPT_DATA" --input-key prompt --label-key label --metadata-key metadata "${SHUF[@]}"
  --num-rollout "$NUM_STEPS" --rollout-batch-size "$BATCH" --n-samples-per-prompt 1
  --global-batch-size 1   # counted in rollout ids: the step's BATCH samples share one (rollout.py)
  "${BATCHING[@]}"
  --loss-type custom_loss --custom-loss-function-path sft.compact_loss.loss
  --disable-compute-advantages-and-returns --disable-rewards-normalization
  --tensor-model-parallel-size "$TP" "${PIPE[@]}" --context-parallel-size 1 "${SP[@]}"
  --qwen-gdn-implementation megatron
  --recompute-granularity full --recompute-method uniform --recompute-num-layers 1
  --use-distributed-optimizer "${OPT[@]}" "${PREC[@]}" "${HOOKS[@]}"
  --optimizer adam --lr "$LR" --min-lr "$MIN_LR" --lr-warmup-iters "$WARMUP" --lr-decay-style cosine
  --lr-decay-iters "$NUM_STEPS" --weight-decay "$WEIGHT_DECAY" --adam-beta1 0.9 --adam-beta2 "$ADAM_BETA2" --clip-grad "$CLIP_GRAD"
  --attention-dropout 0 --hidden-dropout 0 --accumulate-allreduce-grads-in-fp32 --attention-softmax-in-fp32
  --attention-backend "$MEGATRON_ATTN"
  --use-tensorboard --tb-project-name "$RUN/tensorboard" --tb-experiment-name "$(basename "$RUN")"
  "${SAVE[@]}"
  "${EXTRA[@]}"
  "$@"
)
{ env | grep -E '^(RUN|MODEL|MODEL_ARGS|PROMPT_DATA|SFT_DATA_ROOT|NUM_GPUS|BATCH|NUM_STEPS|TP|PP|DECODER_LAST_LAYERS|MAX_TOKENS_PER_GPU|DYNAMIC|LR|MIN_LR|WARMUP|CLIP_GRAD|WEIGHT_DECAY|ADAM_BETA2|MEGATRON_ATTN|OPT_OFFLOAD|PRECISION|LOSS_SCALE|SAVE_HF|SAVE_INTERVAL|SHUFFLE|LOAD|RESUME|SFT_CHUNK_ROWS|LAMPREY_GDN_FP32|PYTORCH_CUDA_ALLOC_CONF)=' | sort
  for repo in "$TRAIN_DIR" "$SLIME_ROOT" "$MEGATRON_ROOT"; do
    git -c safe.directory='*' -C "$repo" log --oneline -1 2> /dev/null || echo "($repo: no git info)"
  done
  sha256sum "$PROMPT_DATA" "$TRAIN_DIR"/sft/*.py; printf '%q ' "${ARGS[@]}"; echo; } > "$RUN/logs/config-$STAMP.txt"

RAY_TMP=/tmp/ray-lamprey-sft
export RAY_ADDRESS="127.0.0.1:$RAY_PORT" RAY_TMPDIR="$RAY_TMP"
ray start --head --node-ip-address 127.0.0.1 --port "$RAY_PORT" --num-gpus "$NUM_GPUS" --disable-usage-stats \
  --dashboard-host 127.0.0.1 --dashboard-port "$RAY_DASH" --temp-dir "$RAY_TMP" > "$RUN/logs/ray-start.log" 2>&1
( set +e +o pipefail
  while true; do
    g=$(nvidia-smi --query-gpu=index,utilization.gpu,memory.used,temperature.gpu,power.draw \
          --format=csv,noheader,nounits 2>/dev/null | tr -d ' ' | paste -sd ';')
    echo "$(date +%s),$g,$(free -g | awk '/Mem:/ {print $3","$7}'),$(cut -d' ' -f1 /proc/loadavg)"
    sleep "$SYS_LOG_INTERVAL"
  done >> "$RUN/logs/sys.csv" 2>/dev/null ) &
SYS_PID=$!
trap 'kill $SYS_PID 2> /dev/null; ray stop --force > /dev/null 2>&1 || true
      cp -r "$RAY_TMP/session_latest/logs" "$RUN/ray-logs-$STAMP" 2>/dev/null || true
      chmod -R a+rX "$RUN/hf" "$RUN/checkpoints" 2>/dev/null || true' EXIT
echo "== $STAMP start (job ${SLURM_JOB_ID:-local}, load $LOAD) ==" >> "$RUN/logs/train.log"
set +e
python3 -u "$SLIME_ROOT/train.py" "${ARGS[@]}" 2>&1 | tee -a "$RUN/logs/train.log"
rc=${PIPESTATUS[0]}
echo "TRAIN_EXIT $rc" | tee -a "$RUN/logs/train.log"
exit "$rc"
