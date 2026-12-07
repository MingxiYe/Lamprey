"""Behaviour counts of runs, read from local trial files only (no text is printed).

python -m traj_stats.behaviour RUN_DIR [RUN_DIR ...] [--pass N]

Per run, over valid trials of the used passes:
  max_tokens steps       agent steps whose stop reason is max_tokens (and in how many tasks)
  long-thinking turns    main-agent turns with >= 100K thinking characters
  no-progress repeats    tool calls with the same tool, same input and same output as the last time
  read-only share        share of tool calls that only read (Read/Grep/Glob/LS or read-only shell)
  Write/Edit per task    Write and Edit tool calls per trial
  median main turns      median number of main-agent turns
  thinking chars / turn  mean thinking characters per main-agent turn
  reflection markers     markers per 1K thinking characters, and share of turns with >= 3 markers
  first grader stage     full / deliverable written / no deliverable / other, from verifier/test-stdout.txt
"""
import argparse
import collections
import hashlib
import json
import os
import re
from .common import load_rows, passes_of, trial_dir, label

LONG_THINK = 100000
MARK = re.compile(r"\b(wait|actually|hmm|hold on|on second thought|let me (?:re-?check|reconsider|step back|verify)|"
                  r"i (?:was|am) wrong|that'?s wrong|mistake|instead|but (?:wait|actually)|rethink)\b", re.I)
READ_SHELL = re.compile(r"^\s*(cat|sed\s+-n|head|tail|grep|egrep|rg|find|ls|wc|nl|less|more|file|stat|tree|strings|xxd|hexdump|objdump|readelf|nm)\b")
RUN_OR_WRITE = re.compile(r"[|;&]\s*(gcc|g\+\+|clang|make|python3?|bash|sh|\./)|>\s*\S|\btee\b")
STATUS = re.compile(r"^\s*(\[(PASS|FAIL)\]|PASS\b|FAIL\b|GRADE:)")


def h(x):
    return hashlib.sha256(json.dumps(x, sort_keys=True, default=str).encode()).hexdigest()


def is_read(name, args):
    if name in ("Read", "Grep", "Glob", "LS"):
        return True
    cmd = args.get("command", "") if isinstance(args, dict) else ""
    return name == "Bash" and isinstance(cmd, str) and bool(READ_SHELL.match(cmd)) and not RUN_OR_WRITE.search(cmd)


def stage(path, reward):
    """Coarse first grader stage. The patterns are generic; adapt them to your grader's output."""
    if reward == 1:
        return "full"
    try:
        lines = open(path, errors="replace").read().splitlines()
    except OSError:
        return "other"
    for l in lines:
        if STATUS.match(l):
            low = l.lower()
            if low.split()[0].strip("[]:") == "pass":
                return "written"
            if re.search(r"missing|not found|empty|does not exist|no such", low):
                return "no deliverable"
            return "written" if "compile" in low else "other"
    txt = "\n".join(lines).lower()
    if re.search(r"missing or empty|not found|does not exist", txt):
        return "no deliverable"
    return "other"


def main_turns(path):
    """{message_id: (thinking_chars, marker_count)} for main-agent turns of a Claude Code stream-json file."""
    th, mk = collections.OrderedDict(), {}
    for l in open(path, errors="replace"):
        if not l.startswith("{"):
            continue
        try:
            e = json.loads(l)
        except ValueError:
            continue
        if e.get("type") != "assistant" or e.get("parent_tool_use_id"):
            continue
        m = e.get("message") or {}
        mid = m.get("id")
        th.setdefault(mid, 0)
        mk.setdefault(mid, 0)
        for b in m.get("content") or []:
            if isinstance(b, dict) and b.get("type") == "thinking":
                t = b.get("thinking") or ""
                th[mid] += len(t)
                mk[mid] += len(MARK.findall(t))
    return {k: (th[k], mk[k]) for k in th}


def analyse(run, n_pass):
    rows = load_rows(run)
    ps = passes_of(rows, n_pass)
    C = collections.Counter()
    turns_per_trial = []
    for (t, p), x in rows.items():
        if p not in ps or not x.get("valid") or x.get("reward") is None:
            continue
        d = trial_dir(run, x)
        if not d:
            continue
        C["trials"] += 1
        C["stage " + stage(os.path.join(d, "verifier", "test-stdout.txt"), x["reward"])] += 1
        try:
            steps = json.load(open(os.path.join(d, "agent", "trajectory.json")))["steps"]
        except (OSError, ValueError, KeyError):
            steps = []
        mt = sum(1 for s in steps if s.get("source") == "agent" and (s.get("extra") or {}).get("stop_reason") == "max_tokens")
        C["max_tokens steps"] += mt
        C["max_tokens tasks"] += mt > 0
        last = {}
        for s in steps:
            res = {r.get("source_call_id"): r.get("content")
                   for r in ((s.get("observation") or {}).get("results") or []) if isinstance(r, dict)}
            for c in s.get("tool_calls") or []:
                C["calls"] += 1
                k = h([c.get("function_name"), c.get("arguments")])
                o = h(res.get(c.get("tool_call_id")))
                C["repeats"] += (k in last and last[k] == o)
                last[k] = o
                C["read calls"] += is_read(c.get("function_name"), c.get("arguments"))
                C["write/edit calls"] += c.get("function_name") in ("Write", "Edit")
        cc = os.path.join(d, "agent", "claude-code.txt")
        if os.path.exists(cc):
            tm = main_turns(cc)
            turns_per_trial.append(len(tm))
            C["turns"] += len(tm)
            for chars, marks in tm.values():
                C["think chars"] += chars
                C["markers"] += marks
                C["long turns"] += chars >= LONG_THINK
                C["turns >=3 markers"] += marks >= 3
    return ps, C, turns_per_trial


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--pass", dest="n_pass", type=int, default=None, help="use the first N passes of each run")
    a = ap.parse_args(argv)
    for r in a.runs:
        ps, C, tt = analyse(r, a.n_pass)
        n, calls, turns = max(C["trials"], 1), max(C["calls"], 1), max(C["turns"], 1)
        med = sorted(tt)[len(tt) // 2] if tt else "-"
        print(f"{label(r)}: passes {len(ps)} | trials {C['trials']}")
        print(f"  max_tokens steps {C['max_tokens steps']} in {C['max_tokens tasks']} trials | "
              f"turns >= {LONG_THINK // 1000}K thinking chars {C['long turns']} | "
              f"no-progress repeats {C['repeats']}/{C['calls']} = {C['repeats'] / calls:.1%}")
        print(f"  read-only calls {C['read calls'] / calls:.1%} | Write/Edit calls {C['write/edit calls']} "
              f"({C['write/edit calls'] / n:.1f} per trial) | median main turns {med} | "
              f"thinking chars per turn {C['think chars'] / turns:,.0f}")
        print(f"  markers per 1K thinking chars {1000 * C['markers'] / max(C['think chars'], 1):.2f} | "
              f"turns with >= 3 markers {C['turns >=3 markers'] / turns:.1%}")
        print(f"  first grader stage: full {C['stage full']}, written {C['stage written']}, "
              f"no deliverable {C['stage no deliverable']}, other {C['stage other']}")


if __name__ == "__main__":
    main()
