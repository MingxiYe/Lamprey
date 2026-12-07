"""Scores of runs on their common tasks, with paired differences against the first run.

python -m traj_stats.scores RUN_DIR [RUN_DIR ...] [--pass N]

A task is common when it is valid in every used pass of every run. Per run the
output gives the full-score count, the mean reward (averaged over passes), the
paired per-task difference against the first run (mean, standard error, tasks
above / below), and pass@k (a task counts if any of the k passes has a full
score) when the run has k > 1 passes. --pass N uses the first N passes of each run.
"""
import argparse
from .common import load_rows, passes_of, valid_rewards, mean_se, label


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pass", dest="n_pass", type=int, default=None, help="use the first N passes of each run")
    a = ap.parse_args(argv)
    data = []
    for r in a.runs:
        rows = load_rows(r)
        ps = passes_of(rows, a.n_pass)
        data.append((label(r), ps, valid_rewards(rows, ps)))
    common = None
    for _, ps, rw in data:
        for p in ps:
            s = set(rw[p])
            common = s if common is None else common & s
    common = sorted(common or [])
    print(f"common valid tasks: {len(common)}")
    avg = []
    for name, ps, rw in data:
        avg.append({t: sum(rw[p][t] for p in ps) / len(ps) for t in common})
    for i, (name, ps, rw) in enumerate(data):
        v = [avg[i][t] for t in common]
        # full-score count: mean over passes of per-pass full counts
        full = sum(sum(rw[p][t] == 1 for t in common) for p in ps) / len(ps)
        line = f"{name}: passes {len(ps)} | full {full:.1f} | mean {sum(v) / max(len(v), 1):.3f}"
        if len(ps) > 1:
            k = sum(any(rw[p][t] == 1 for p in ps) for t in common)
            line += f" | pass@{len(ps)} {k}"
        if i > 0:
            d = [avg[i][t] - avg[0][t] for t in common]
            m, se = mean_se(d)
            line += (f" | vs first {m:+.3f} (se {se:.3f}) | above {sum(x > 0 for x in d)}"
                     f", below {sum(x < 0 for x in d)}, equal {sum(x == 0 for x in d)}")
        print(line)


if __name__ == "__main__":
    main()
