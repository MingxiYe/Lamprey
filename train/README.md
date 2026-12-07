# train/sft

Supervised fine-tuning inside a [slime](https://github.com/THUDM/slime) container (Megatron-LM backend). Import it as
the Python package `sft` with `train/` on `PYTHONPATH` (`train.sh` does this).

Samples are `{"input_ids": [...], "spans": [[start, end, weight, kind]]}`. Tokens in a span with weight `w` are
supervised; `kind` is a free-form label. Weight-0 spans and everything outside spans are not supervised.

| File | Role |
|---|---|
| `rollout.py` | slime rollout function: turns spans into an integer loss mask |
| `compact_loss.py` | span-weighted NLL on only the supervised rows, chunked output layer |
| `fp16step.py`, `fp32init.py`, `init.py` | fp16 step fix, Gated DeltaNet fp32 patches, init hook |
| `make_prompts.py`, `plan_steps.py` | prompt file from sample directories; step planner with a memory model |
| `train.sh` | launcher (run it inside the container) |
| `train-27b.sbatch.example` | Slurm template for one 8-GPU node |
| `test_sft.py` | CPU unit tests: `cd train && python3 -m unittest sft.test_sft` |

## Required env (train.sh)

`RUN` (fresh absolute dir), `MODEL` (HF snapshot), `MODEL_ARGS` (slime `scripts/models/*.sh`), `PROMPT_DATA`,
`SFT_DATA_ROOT` (sample paths in the prompt file are relative to it), `NUM_GPUS`, `LR` (no default).
Everything else has a default; see the header of `train.sh`. All values are logged to `$RUN/logs/config-<time>.txt`.

## Example launch

```bash
python3 train/sft/make_prompts.py --root "$SFT_DATA_ROOT" --dirs my-dataset --out "$PROMPT_DATA"
# inside the slime container, one 8-GPU node:
RUN=/out/run1 MODEL=/models/m MODEL_ARGS=/root/slime/scripts/models/<arch>.sh PROMPT_DATA=$PROMPT_DATA \
SFT_DATA_ROOT=$SFT_DATA_ROOT NUM_GPUS=8 TP=4 PP=2 DECODER_LAST_LAYERS=30 OPT_OFFLOAD=1 \
PRECISION=fp16 LOSS_SCALE=0.0625 BATCH=8 NUM_STEPS=100 SHUFFLE=0 LR=<set me> bash train/sft/train.sh
```

## How it fits 27B / 256K on 8 GPUs

- Samples carry spans; `rollout.py` turns them into an integer mask whose shares sum exactly to `MASK_SCALE * weight`
  per span. All samples of a step share one rollout id, so the loss is exactly the span-weighted mean NLL of the step,
  independent of how samples split across micro-batches and ranks.
- `compact_loss.py` computes the weighted NLL per span and returns only the supervised rows' hidden states. The output
  layer and vocab-parallel cross entropy run chunk by chunk with recompute, so full-vocabulary logits for 256K-token
  samples never exist.
- fp16 compute with fp32 master weights, gradients and Adam. A fixed loss scale is unscaled once per step
  (`fp16step.py`).
- The numerically fragile Gated DeltaNet parts (delta-rule output, gated output norm) run in fp32 (`fp32init.py`).
- TP4 x PP2 with sequence parallel, CPU-offloaded optimizer and full recompute, one sample per micro-batch, on one
  8-GPU node. `plan_steps.py` orders samples so long ones do not run back to back on the first pipeline stage.
