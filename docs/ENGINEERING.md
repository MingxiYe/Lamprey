# Engineering: full-parameter SFT of a 27B model at 256K context on one 8-GPU node

Agent trajectories are long: a single sample can be hundreds of thousands of tokens. Lamprey trains a 27B hybrid model (gated DeltaNet + attention) on such samples, full-parameter, on **one node of 8 × H800**. This page lists what that took.

## Parallelism and memory

| Choice | Why |
|---|---|
| **TP 4 × PP 2**, sequence parallel, context parallel 1 | Fits the model and a 256K sample per pipeline stage; the last stage takes fewer layers (`DECODER_LAST_LAYERS`) because it also holds the output layer |
| **Full activation recompute** (uniform, 1 layer) | Activations of a 256K sequence would not fit otherwise |
| **Distributed optimizer, fully offloaded to CPU** (precision-aware, overlapped device↔host copies) | fp32 Adam state for 27B parameters stays out of GPU memory |
| **One sample per micro-batch, ordered by a step planner** (`train/sft/plan_steps.py`) | A memory model per pipeline stage (fixed part + per-token terms) keeps consecutive long samples apart on the first stage, which holds activations of more than one micro-batch; the plan and its digest are written out for reproducibility |
| **No optimizer state in checkpoints**; HF-format export per save | Checkpoints stay small; the exported weights go straight to inference |

## The loss: never materialise the logits

With a 248K vocabulary, the fp32 logits of a long supervised sample cost about 0.5 GiB per thousand rows on the last stage, so tens of GiB for one long sample. `train/sft/compact_loss.py`:

1. **Keeps only the supervised rows.** The output layer returns the hidden states of supervised positions only, gathered over sequence parallel.
2. **Chunks the output layer and the cross-entropy.** It runs the output layer plus vocab-parallel cross-entropy over a fixed number of rows at a time, recomputing each chunk in backward (activation checkpoint). At most one chunk of logits exists at any time. Megatron's fused linear cross-entropy only runs on Blackwell; this path works on Hopper.
3. **Exact weighted means across micro-batches and ranks.** Each span's weight is spread over its tokens as integer shares of a fixed scale, so slime's per-step denominators give exactly `Σ_span w · mean NLL(span) / Σ w`, whichever micro-batch or rank a span lands on.

## Precision

| Patch (loaded through slime's hook options, no fork) | What it does |
|---|---|
| fp16 compute, fp32 master weights / gradients / Adam | bf16-like speed with a smaller rounding error: on a 4B model, the gradient error against an fp32 reference was about 0.17, versus about 0.55 for bf16 |
| `fp16step.py`: fixed loss scale (1/16), unscaled once per step | No dynamic-scaler skips; enough headroom on the longest samples |
| `fp32init.py`: gated-DeltaNet delta-rule output and gated output norm in fp32 | The fp16 backward of the gated norm overflowed on long sequences |

## Correctness: a silent attention-gradient bug

On Hopper, TransformerEngine routed packed-sequence (THD) attention with head dimension 256 to the cuDNN backend. **With cuDNN 9.14 the backward pass is wrong:**
- about 20 % relative error in dQ / dK / dV, against ~0.25 % for a correct bf16 kernel;
- up to 6× on dK with grouped-query attention;
- no error and no NaN, so training just continues on bad gradients.

**Fix:** use FlashAttention, or cuDNN ≥ 9.28. We reported it upstream.

Before a long run, check your stack: compare attention gradients of your exact layout (packed vs. padded, your head dimension, GQA) against an fp32 reference.

## Serving-side notes for long agent runs

- **Compact before the server refuses.** The server rejects a prompt longer than the context window minus the maximum output length (262,144 − 65,536). Claude Code's default 80 % compaction point leaves almost no margin. 70 % does.
- **Pin the tool-call and reasoning parsers to the student model.** The proxy's regeneration path parses the continuation with the same tool-call format the server uses.
