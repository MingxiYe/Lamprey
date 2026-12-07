"""Span-weighted SFT loss for slime + Megatron with a chunked output layer.

Data: samples are {"input_ids", "spans": [[start, end, weight, kind]]}, loaded by rollout.py. The sample's loss mask
holds, on every token of a span with weight w, an integer share of MASK_SCALE * w; the shares sum exactly to
MASK_SCALE * w over the span (tokens outside spans: 0). Every sample of one optimizer step has the same rollout_id, so
slime's ``rollout_mask_sums`` (the reducer's per-sample denominator) is MASK_SCALE * W, W = the step's total span
weight. The loss of a micro-batch is

    sum over its supervised tokens of  mask * (-log p)  /  rollout_mask_sums  *  global_batch_size

slime counts the global batch in rollout ids (one per step here, --global-batch-size 1), multiplies the loss by
num_microbatches / step_global_batch_size * dp, and Megatron averages over micro-batches and data-parallel ranks, so
the step's loss is exactly  sum_s w_s * mean NLL(span s) / W : every span counts by its weight, whatever sample,
micro-batch or rank it lands in (the global_batch_size factor, 1 here, cancels slime's division by the step's rollout
count; the rollout function asserts global_batch_size 1). The logged train/loss is the sum of the micro-batches'
reported values / step_global_batch_size, i.e. the same weighted mean. (A span's weight can be chosen as its token
count to get a plain per-token mean; that is a data choice, this module is agnostic.)
Run with --loss-type custom_loss --custom-loss-function-path sft.compact_loss.loss and
--disable-compute-advantages-and-returns (no extra log-prob forward), --debug-train-only (no SGLang).

Memory: full-response logits are [rows, vocab / TP] in fp32 (slime converts the whole block); that is about 0.5 GiB
per thousand rows on the last pipeline stage, so a 100K-row sample would need ~50 GiB for the logits alone. Here the
output layer returns only the supervised rows' hidden states (gathered over sequence parallel), and the loss runs the
output layer + vocab-parallel cross entropy over CHUNK_ROWS rows at a time, each chunk recomputed in backward
(activation checkpoint): at most one chunk's [CHUNK_ROWS, vocab / TP] logits exist. Megatron's fused linear cross
entropy (LinearCrossEntropyModule) only runs on compute capability 10 (Blackwell), not on Hopper (9). Context
parallel size must be 1.

Installed by ``install()`` (--custom-megatron-init-path sft.init.init), with this package's parent directory on
PYTHONPATH.
"""
from __future__ import annotations

import collections
import logging
import os
from dataclasses import dataclass, field
from typing import Any, Callable

import torch
from torch.utils.checkpoint import checkpoint

logger = logging.getLogger(__name__)

MASK_SCALE = 1 << 22
CHUNK_ROWS = int(os.environ.get("SFT_CHUNK_ROWS", "4096"))
STATS: collections.Counter = collections.Counter()


@dataclass
class SftRows:
    """The supervised rows of one micro-batch in the packed stream (prediction row = target position - 1)."""
    rows: torch.Tensor          # long [N]
    targets: torch.Tensor       # long [N]
    weights: torch.Tensor       # float32 [N] mask values
    extra: dict = field(default_factory=dict)   # output layer, its unwrapped forward and call keywords
    cu: Any = None              # the micro-batch's cu_seqlens tensor, held so its address cannot be reused while registered


def build_rows(unconcat_tokens, total_lengths, response_lengths, loss_masks, starts, device) -> SftRows:
    """starts[i]: where sample i begins in the packed stream (cu_seqlens_q[i]); its response is the last
    response_lengths[i] of its total_lengths[i] tokens; loss_masks[i] covers the response."""
    rows, tgts, wts = [], [], []
    for tok, tl, rl, m, s in zip(unconcat_tokens, total_lengths, response_lengths, loss_masks, starts):
        tl, rl, s = int(tl), int(rl), int(s)
        m = m.to(device)
        j = torch.nonzero(m > 0).flatten()
        if j.numel() == 0:
            continue
        p = (tl - rl) + j                         # target positions in the sample
        if int(p.min()) < 1:
            raise ValueError("a supervised token at position 0 has no prediction row")
        rows.append(s + p - 1)
        tgts.append(tok.to(device)[p])
        wts.append(m[j].to(torch.float32))
    if not rows:
        z = torch.zeros(0, dtype=torch.long, device=device)
        return SftRows(z, z.clone(), torch.zeros(0, dtype=torch.float32, device=device))
    return SftRows(torch.cat(rows), torch.cat(tgts), torch.cat(wts))


def chunked_weighted_nll(hidden: torch.Tensor, targets: torch.Tensor, weights: torch.Tensor,
                         logits_fn: Callable[[torch.Tensor], torch.Tensor],
                         nll_fn: Callable[[torch.Tensor, torch.Tensor], torch.Tensor],
                         chunk: int = CHUNK_ROWS) -> torch.Tensor:
    """sum_i weights_i * NLL(target_i | hidden_i), the output layer + cross entropy run chunk by chunk and recomputed
    in backward. hidden [N, 1, H]; logits_fn: [n, 1, H] -> [n, 1, V(/TP)]; nll_fn(logits [n, 1, V], targets [n, 1])
    -> [n, 1] (Megatron: vocab_parallel_cross_entropy)."""
    def one(h, t, w):
        return (nll_fn(logits_fn(h).float(), t.view(-1, 1)).view(-1) * w).sum()

    total = hidden.new_zeros((), dtype=torch.float32)
    n = hidden.size(0)
    if n == 0:
        return total + 0 * hidden.sum()
    for s in range(0, n, chunk):
        e = min(n, s + chunk)
        total = total + checkpoint(one, hidden[s:e], targets[s:e], weights[s:e], use_reentrant=False)
    return total


def step_loss(total_weighted_nll: torch.Tensor, rollout_mask_sums, global_batch_size: int) -> torch.Tensor:
    """The micro-batch's share of the per-span weighted mean (see the module docstring)."""
    d = rollout_mask_sums
    d = torch.stack([x.reshape(()) for x in d]) if isinstance(d, (list, tuple)) else d.reshape(-1)
    d = d.to(torch.float64)
    if d.numel() == 0 or not bool((d > 0).all()) or not bool((d == d[0]).all()):
        raise ValueError("rollout_mask_sums must be one positive value per step (all samples share a rollout_id)")
    return (total_weighted_nll.to(torch.float64) / d[0] * global_batch_size).to(torch.float32)


# ---------------------------------------------------------------- Megatron / slime glue (GPU processes only)

# Layouts of the micro-batches whose loss has not run yet, keyed by the device pointer of their cu_seqlens_q. Each entry holds its cu tensor, so no other tensor can take that address while it is
# registered; loss() releases the entry once it has run (kept with --recompute-loss-function, which re-runs the loss
# in backward), and the size bound is a backstop: at most the pipeline size of micro-batches are in flight (1F1B).
_LAYOUTS: "collections.OrderedDict[int, SftRows]" = collections.OrderedDict()
LAYOUTS_MAX = 16


def _register(lay: SftRows) -> None:
    key = lay.cu.data_ptr()
    _LAYOUTS[key] = lay
    _LAYOUTS.move_to_end(key)
    while len(_LAYOUTS) > LAYOUTS_MAX:
        _LAYOUTS.popitem(last=False)
        STATS["layouts_evicted"] += 1


def _release(key: int, args) -> None:
    if not getattr(args, "recompute_loss_function", False):
        _LAYOUTS.pop(key, None)
_ACTIVE: dict[str, Any] = {}            # during a GPTModel.forward: {"lay": SftRows, "layer": output layer}


def _patch_get_batch() -> None:
    import slime.backends.megatron_utils.model as model_mod
    from megatron.core import mpu
    orig = model_mod.get_batch

    def get_batch(data_iterator, keys, pad_multiplier=128, allgather_cp=False):
        batch = orig(data_iterator, keys, pad_multiplier, allgather_cp)
        if "loss_masks" not in batch or batch.get("loss_masks") is None:
            return batch
        if mpu.get_context_parallel_world_size() != 1 or allgather_cp:
            raise RuntimeError("sft needs context parallel size 1")
        if not mpu.is_pipeline_last_stage():
            return batch                  # no output layer and no loss on this stage
        cu = batch["packed_seq_params"].cu_seqlens_q
        starts = cu.tolist()
        lay = build_rows(batch["unconcat_tokens"], batch["total_lengths"], batch["response_lengths"],
                         batch["loss_masks"], starts, batch["tokens"].device)
        lay.cu = cu
        _register(lay)
        STATS["micro_batches"] += 1
        STATS["rows"] += int(lay.rows.numel())
        if STATS["micro_batches"] <= 32 or STATS["micro_batches"] % 200 == 0:
            logger.info("sft: micro-batch %d: %d tokens, %d supervised rows, %d samples; %s",
                        STATS["micro_batches"], int(batch["tokens"].numel()), int(lay.rows.numel()),
                        len(batch["total_lengths"]), dict(STATS, layouts=len(_LAYOUTS)))
        return batch

    model_mod.get_batch = get_batch


def _wrap_output_class(cls) -> None:
    """While a GPTModel.forward with an sft layout runs, the output layer returns the supervised rows' hidden states
    (gathered over sequence parallel) instead of logits; the loss runs the layer itself, chunk by chunk."""
    if getattr(cls.forward, "_sft", False):
        return
    orig = cls.forward

    def forward(self, input_, *args, **kwargs):
        lay = _ACTIVE.get("lay")
        if lay is None or self is not _ACTIVE.get("layer"):
            return orig(self, input_, *args, **kwargs)
        for name, val in zip(("weight", "runtime_gather_output"), args):
            kwargs[name] = val
        if getattr(self, "sequence_parallel", False):
            from megatron.core.tensor_parallel.mappings import gather_from_sequence_parallel_region
            group = getattr(self, "tp_group", None)
            full = gather_from_sequence_parallel_region(input_, group=group) if group is not None else \
                gather_from_sequence_parallel_region(input_)
        else:
            full = input_
        lay.extra.update(layer=self, orig=orig, kwargs=kwargs)
        STATS["output_rows_returned"] += 1
        return full.index_select(0, lay.rows), None

    forward._sft = True
    cls.forward = forward


def _patch_model_forward() -> None:
    from megatron.core.models.gpt.gpt_model import GPTModel
    orig = GPTModel.forward

    def forward(self, *args, **kwargs):
        psp = kwargs.get("packed_seq_params")
        lay = _LAYOUTS.get(psp.cu_seqlens_q.data_ptr()) if (psp is not None and getattr(self, "post_process", True)) else None
        if lay is not None and getattr(self, "output_layer", None) is not None:
            _wrap_output_class(type(self.output_layer))
            _ACTIVE.update(lay=lay, layer=self.output_layer)
        try:
            return orig(self, *args, **kwargs)
        finally:
            _ACTIVE.clear()

    GPTModel.forward = forward


def _layer_logits(lay: SftRows) -> Callable[[torch.Tensor], torch.Tensor]:
    layer, orig, kw = lay.extra["layer"], lay.extra["orig"], dict(lay.extra["kwargs"])

    w = kw.get("weight") if kw.get("weight") is not None else getattr(layer, "weight", None)

    def logits(h: torch.Tensor) -> torch.Tensor:
        # the rows were gathered once in forward; that gather's backward sums the ranks' partial input gradients, so
        # the layer's own sequence-parallel gather and input-gradient all-reduce are off here.
        # Megatron's Float16Module casts the last stage's output (these hidden rows) to fp32; the layer runs in the
        # weights' dtype, so cast back (fp16 -> fp32 -> fp16 is exact).
        if w is not None and h.dtype != w.dtype:
            h = h.to(w.dtype)
        saved = {k: getattr(layer, k, None) for k in ("sequence_parallel", "allreduce_dgrad", "disable_grad_reduce")}
        try:
            if saved["sequence_parallel"]:
                layer.sequence_parallel, layer.allreduce_dgrad, layer.disable_grad_reduce = False, False, True
            out = orig(layer, h, **kw)
        finally:
            for k, v in saved.items():
                setattr(layer, k, v)
        return out[0] if isinstance(out, tuple) else out

    return logits


def loss(args, batch, logits, sum_of_sample_mean):
    """slime custom loss. `logits` is what the patched output layer returned: [1, N, H] hidden rows."""
    from megatron.core.tensor_parallel import vocab_parallel_cross_entropy
    key = batch["packed_seq_params"].cu_seqlens_q.data_ptr()
    lay = _LAYOUTS.get(key)
    if lay is None:
        raise RuntimeError("sft: no row layout for this micro-batch")
    hidden = logits.reshape(-1, 1, logits.size(-1))
    if hidden.size(0) != lay.rows.numel():
        raise RuntimeError(f"sft: model returned {hidden.size(0)} rows, layout has {lay.rows.numel()}")
    if lay.rows.numel() and "layer" not in lay.extra:
        raise RuntimeError("sft: the output layer did not run in compact mode")
    total = chunked_weighted_nll(hidden, lay.targets, lay.weights,
                                 _layer_logits(lay) if lay.rows.numel() else (lambda h: h),
                                 lambda lg, t: vocab_parallel_cross_entropy(lg, t))
    out = step_loss(total, batch["rollout_mask_sums"], args.global_batch_size)
    _release(key, args)           # the chunks' recompute keeps `lay` through its closure, not through the registry
    return out, {"loss": out.detach()}


def install(*_args, **_kwargs) -> None:
    _patch_get_batch()
    _patch_model_forward()
    logger.info("sft: compact supervised rows + chunked output layer (chunk %d rows, mask scale %d)",
                CHUNK_ROWS, MASK_SCALE)
