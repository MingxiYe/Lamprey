"""Shared loaders for run directories (results.jsonl + trials/<trial_name>/...)."""
import json
import os
import re
import glob


def load_rows(run):
    """Rows of results.jsonl; the last row wins for the same (task, pass)."""
    rows = {}
    with open(os.path.join(run, "results.jsonl")) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            x = json.loads(line)
            rows[(x["task"], x.get("pass", 0))] = x
    return rows


def passes_of(rows, n_pass=None):
    """Pass indices to use. Default: passes holding at least half as many valid
    tasks as pass 0 (a barely started extra pass is ignored). With n_pass, the first n_pass indices."""
    cnt = {}
    for (t, p), x in rows.items():
        if x.get("valid") and x.get("reward") is not None:
            cnt[p] = cnt.get(p, 0) + 1
    ps = sorted(cnt)
    if n_pass:
        return ps[:n_pass]
    if not ps:
        return []
    top = max(cnt.values())
    return [p for p in ps if cnt[p] >= top / 2]


def valid_rewards(rows, passes):
    """{pass: {task: reward}} for valid rows."""
    return {p: {t: x["reward"] for (t, q), x in rows.items()
                if q == p and x.get("valid") and x.get("reward") is not None} for p in passes}


def trial_dir(run, row):
    d = os.path.join(run, "trials", row.get("trial_name") or "")
    return d if row.get("trial_name") and os.path.isdir(d) else None


def mean_se(v):
    n = len(v)
    if n == 0:
        return float("nan"), float("nan")
    m = sum(v) / n
    if n < 2:
        return m, float("nan")
    sd = (sum((x - m) ** 2 for x in v) / (n - 1)) ** 0.5
    return m, sd / n ** 0.5


def label(run):
    return os.path.basename(os.path.normpath(run))
