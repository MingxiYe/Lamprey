"""SFT "rollout" for slime (--rollout-function-path sft.rollout.generate_rollout, with --debug-train-only): no
generation, only precomputed samples.

Each prompt row's metadata names a sample file ({"input_ids", "spans": [[start, end, weight, kind]]}; paths relative to
$SFT_DATA_ROOT). `kind` is a free-form label and is not used here. The prompt part ends at the first span with positive
weight; the loss mask gives every token of a span with weight w an integer share of MASK_SCALE * w (shares differ by
at most one and sum exactly to MASK_SCALE * w), 0 elsewhere. Spans with weight 0 are skipped. All samples of the step
get rollout_id = this rollout's id, so slime's rollout_mask_sums is MASK_SCALE * (the step's total span weight); see
compact_loss.py for why that gives a span-weighted mean. slime counts --global-batch-size in rollout ids, so the
launcher passes --global-batch-size 1 and --rollout-batch-size <samples per step>.
"""
from __future__ import annotations

import json
import os
from pathlib import Path

MASK_SCALE = 1 << 22   # must equal compact_loss.MASK_SCALE (checked in generate_rollout; duplicated so that this
                       # file imports without torch)


def encode_mask(n_tokens: int, spans: list, prompt_len: int) -> list[int]:
    """Integer loss mask over the response (tokens prompt_len..n_tokens). A span [a, b) of weight w > 0 gets shares
    that differ by at most one and sum to exactly round(MASK_SCALE * w)."""
    mask = [0] * (n_tokens - prompt_len)
    for a, b, w, _kind in spans:
        if w <= 0:
            continue
        total = round(MASK_SCALE * float(w))
        n = b - a
        base, rem = divmod(total, n)
        if base < 1:
            raise ValueError(f"span of {n} tokens too long for MASK_SCALE {MASK_SCALE}")
        for i in range(n):
            mask[a - prompt_len + i] = base + (1 if i < rem else 0)
    return mask


def load_sample(path: str | Path) -> tuple[list[int], list[int], int]:
    d = json.loads(Path(path).read_text())
    ids, spans = d["input_ids"], [s for s in d["spans"] if s[2] > 0]
    if not spans:
        raise ValueError(f"{path}: no supervised span")
    prompt_len = min(a for a, _b, _w, _k in spans)
    return ids, encode_mask(len(ids), spans, prompt_len), prompt_len


def generate_rollout(args, rollout_id, data_source, evaluation: bool = False):
    from .compact_loss import MASK_SCALE as cl_scale
    if cl_scale != MASK_SCALE:
        raise RuntimeError("MASK_SCALE differs between rollout.py and compact_loss.py")
    if evaluation:
        raise RuntimeError("sft has no rollout evaluation (run with --debug-train-only)")
    # all samples of a call share this rollout_id, so one rollout per step = one optimizer step per call
    if args.n_samples_per_prompt != 1 or args.global_batch_size != 1:
        raise RuntimeError("sft needs n_samples_per_prompt 1 and global_batch_size 1 (one rollout id = one "
                           "optimizer step of rollout_batch_size samples): the loss normalises per step")
    root = Path(os.environ.get("SFT_DATA_ROOT", "."))
    groups = data_source.get_samples(args.rollout_batch_size)
    for group in groups:
        for sample in group:
            ids, mask, prompt_len = load_sample(root / sample.metadata["sample_path"])
            sample.tokens = ids
            sample.response_length = len(ids) - prompt_len
            sample.loss_mask = mask
            sample.reward = 0
            sample.rollout_id = rollout_id
    return groups
