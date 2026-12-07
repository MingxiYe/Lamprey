#!/usr/bin/env python3
"""Step planner for long-sample SFT with one sample per micro-batch (prompt file read in order, SHUFFLE=0).

Why plan: under 1F1B pipeline scheduling the first stage still holds the previous micro-batch's activations while it
runs the next one, so two long samples in a row cost more memory than one long sample. The planner orders the samples
inside each step so that a long sample never directly follows another long one, and checks a memory model.

Memory model (GiB; K = 1,000 tokens of a micro-batch). The defaults were fitted for a 27B hybrid model, fp16,
TP4 x PP2, full recompute; refit them with --stage1-* / --last-* for other setups:
  first stage: STAGE1_BASE + STAGE1_PREV * K(previous micro-batch) + STAGE1_CUR * K(this one)
  last stage:  LAST_BASE + LAST_CUR * K(this one)   (the output layer is chunked, see compact_loss.py)
Every modelled peak of a planned step must stay within --budget (GiB per GPU).

Heavy-first steps: the first --gate-steps steps carry the heaviest samples (the longest, the most supervised, then the
next longest) alternating with the shortest ones, so peak memory and numerics are tested at the start of the same
job. The rest is shuffled with --seed and cut into steps of --batch; a step over budget swaps its longest sample with
the shortest sample of a later step. Samples that exceed the budget alone are dropped (and counted in the plan file).

Layout as in make_prompts.py (ROOT/<dir>/manifest.jsonl + samples/). Output: --out prompts (steps in order, one row per
sample, metadata.step) and <out>.plan.json (summary).
  python3 plan_steps.py --root ROOT --dirs dataset-a dataset-b --out prompts.jsonl --batch 8 [--seed 0]
"""
import argparse
import json
import random
from pathlib import Path

PLACEHOLDER_PROMPT = [{"role": "user", "content": "__SFT_SAMPLE__"}]

MODEL = {"stage1_base": 22.6, "stage1_prev": 0.081, "stage1_cur": 0.143, "last_base": 24.0, "last_cur": 0.20}


def stage1(prev_k: float, cur_k: float, m=MODEL) -> float:
    return m["stage1_base"] + m["stage1_prev"] * prev_k + m["stage1_cur"] * cur_k


def last_stage(k: float, m=MODEL) -> float:
    return m["last_base"] + m["last_cur"] * k


def step_peak(step: list[dict], m=MODEL) -> float:
    ks = [s["tokens"] / 1000 for s in step]
    peaks = [stage1(ks[i - 1] if i else 0.0, k, m) for i, k in enumerate(ks)] + [last_stage(k, m) for k in ks]
    return max(peaks)


def interleave(step: list[dict]) -> list[dict]:
    """Longest, shortest, 2nd longest, 2nd shortest, ...: a long micro-batch always follows a short one."""
    s = sorted(step, key=lambda x: -x["tokens"])
    out, i, j = [], 0, len(s) - 1
    while i <= j:
        out.append(s[i]); i += 1
        if i <= j:
            out.append(s[j]); j -= 1
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--batch", type=int, required=True, help="samples per optimizer step")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--gate-steps", type=int, default=2)
    ap.add_argument("--budget", type=float, default=70.5, help="modelled GiB per GPU a step may reach")
    for k, v in MODEL.items():
        ap.add_argument("--" + k.replace("_", "-"), type=float, default=v)
    a = ap.parse_args()
    m = {k: getattr(a, k) for k in MODEL}
    root = Path(a.root)
    samples = []
    for d in a.dirs:
        with open(root / d / "manifest.jsonl") as mf:
            for line in mf:
                r = json.loads(line)
                rel = f"{d}/samples/{r['sample']}.json"
                spans = json.loads((root / rel).read_text())["spans"]
                sup = sum(e - s for s, e, w, _ in spans if w > 0)
                if sup == 0:
                    continue
                samples.append({"rel": rel, "tokens": r["tokens"], "sup": sup})
    too_big = [s for s in samples
               if last_stage(s["tokens"] / 1000, m) > a.budget or stage1(0, s["tokens"] / 1000, m) > a.budget]
    samples = [s for s in samples if s not in too_big]
    if not samples:
        raise SystemExit("no sample fits the budget")

    # heavy-first steps: the heaviest samples, each step alternating with the shortest samples
    half = a.gate_steps * a.batch // 2
    by_len = sorted(samples, key=lambda s: -s["tokens"])
    most_sup = max(samples, key=lambda s: s["sup"])
    heavy = [by_len[0]] + ([most_sup] if most_sup is not by_len[0] else []) + \
            [s for s in by_len[1:] if s is not most_sup]
    heavy = heavy[:half]
    light = [s for s in sorted(samples, key=lambda s: s["tokens"]) if s not in heavy][:half]
    gate_ids = {id(s) for s in heavy + light}
    gate = []
    for g in range(a.gate_steps):
        h = heavy[g * a.batch // 2:(g + 1) * a.batch // 2]
        l = light[g * a.batch // 2:(g + 1) * a.batch // 2]
        gate.append([x for pair in zip(h, l) for x in pair])

    rest = [s for s in samples if id(s) not in gate_ids]
    random.Random(a.seed).shuffle(rest)
    n_steps = len(rest) // a.batch
    dropped = rest[n_steps * a.batch:]
    steps = [interleave(rest[i * a.batch:(i + 1) * a.batch]) for i in range(n_steps)]
    # repair: a step over budget swaps its longest sample with the shortest of a later step
    for i, st in enumerate(steps):
        tries = 0
        while step_peak(st, m) > a.budget and tries < 20:
            j = (i + 1 + tries) % len(steps)
            longest = max(st, key=lambda x: x["tokens"])
            shortest = min(steps[j], key=lambda x: x["tokens"])
            st[st.index(longest)], steps[j][steps[j].index(shortest)] = shortest, longest
            steps[i], steps[j] = interleave(st), interleave(steps[j])
            st = steps[i]
            tries += 1
    plan = gate + steps
    peaks = [step_peak(st, m) for st in plan]
    with open(a.out, "w") as f:
        for si, st in enumerate(plan):
            for s in st:
                f.write(json.dumps({"prompt": PLACEHOLDER_PROMPT, "label": "",
                                    "metadata": {"sample_path": s["rel"], "tokens": s["tokens"],
                                                 "supervised_tokens": s["sup"], "step": si + 1}}) + "\n")
    summary = {"samples_in": len(samples) + len(too_big), "over_budget_alone_dropped": len(too_big),
               "steps": len(plan), "gate_steps": a.gate_steps, "samples_planned": sum(len(s) for s in plan),
               "remainder_not_in_this_epoch": len(dropped),
               "tokens": sum(s["tokens"] for st in plan for s in st),
               "max_modelled_peak_gib": round(max(peaks), 1) if peaks else None,
               "steps_over_budget": sum(p > a.budget for p in peaks),
               "gate_peaks_gib": [round(p, 1) for p in peaks[: a.gate_steps]],
               "gate_samples_k": [[round(s["tokens"] / 1000) for s in st] for st in gate]}
    Path(a.out).with_suffix(".plan.json").write_text(json.dumps(summary, indent=1))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
