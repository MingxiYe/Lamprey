#!/usr/bin/env python3
"""Prompt rows for SFT (slime --prompt-data): one row per sample file, metadata pointing at the sample file relative
to SFT_DATA_ROOT (rollout.py reads it). The prompt is a placeholder (slime's data source wants a message list; the
tokens come from the sample file).

Layout: ROOT/<dir>/manifest.jsonl with one JSON object per line, {"sample": <name>, "tokens": <total tokens>, ...};
the sample itself is ROOT/<dir>/samples/<name>.json ({"input_ids", "spans": [[start, end, weight, kind]]}).
  python3 make_prompts.py --root ROOT --dirs dataset-a dataset-b --out prompts.jsonl [--longest N] [--most-supervised N]
--longest / --most-supervised: keep only the N longest samples / those with the most supervised tokens (memory smoke
tests). Samples without a positive-weight span are skipped.
"""
import argparse
import json
from pathlib import Path

PLACEHOLDER_PROMPT = [{"role": "user", "content": "__SFT_SAMPLE__"}]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", required=True)
    ap.add_argument("--dirs", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--longest", type=int, default=0)
    ap.add_argument("--most-supervised", type=int, default=0)
    a = ap.parse_args()
    rows = []
    for d in a.dirs:
        with open(Path(a.root) / d / "manifest.jsonl") as mf:
            for line in mf:
                r = json.loads(line)
                rel = f"{d}/samples/{r['sample']}.json"
                spans = json.loads((Path(a.root) / rel).read_text())["spans"]
                sup = sum(e - s for s, e, w, _ in spans if w > 0)
                if sup == 0:
                    continue
                rows.append({"prompt": PLACEHOLDER_PROMPT, "label": "",
                             "metadata": {"sample_path": rel, "tokens": r["tokens"], "supervised_tokens": sup}})
    if a.longest:
        rows = sorted(rows, key=lambda x: -x["metadata"]["tokens"])[: a.longest]
    if a.most_supervised:
        rows = sorted(rows, key=lambda x: -x["metadata"]["supervised_tokens"])[: a.most_supervised]
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(f"{len(rows)} rows -> {a.out}; tokens {sum(r['metadata']['tokens'] for r in rows)}, "
          f"supervised {sum(r['metadata']['supervised_tokens'] for r in rows)}")


if __name__ == "__main__":
    main()
