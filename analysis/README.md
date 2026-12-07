# analysis

Small tools to measure and audit agent runs stored as harbor trial directories.
Everything runs on CPU from local files. Output is counts and aggregates; no
trajectory text is printed.

## Run layout

```
RUN_DIR/results.jsonl          one row per trial: task, pass, valid, reward, trial_name, ...
RUN_DIR/trials/<trial_name>/agent/trajectory.json     ATIF steps
RUN_DIR/trials/<trial_name>/agent/claude-code.txt     Claude Code stream-json
RUN_DIR/trials/<trial_name>/verifier/test-stdout.txt  grader output
```

## traj_stats

Run from this directory (`cd analysis`).

### Scores

```
python -m traj_stats.scores RUN_DIR [RUN_DIR ...] [--pass N]
```

Compares runs on the tasks that are valid in every used pass of every run.
Per run: full-score count (mean over passes), mean reward (mean over passes),
pass@k when the run has k > 1 passes (a task counts when any pass scores
full), and, for every run after the first, the paired per-task difference to
the first run: mean, standard error, and the number of tasks above, below
and equal. `--pass N` uses the first N passes of each run. By default a pass is
used when it holds at least half as many valid tasks as the largest pass, so a
barely started extra pass is ignored.

### Behaviour

```
python -m traj_stats.behaviour RUN_DIR [RUN_DIR ...] [--pass N]
```

Per run, over valid trials:

- steps that stopped on max_tokens, and in how many trials;
- main-agent turns with at least 100K thinking characters;
- no-progress repeats: a tool call with the same tool, input and output as the
  last time it ran, as a share of all calls;
- read-only share of tool calls (Read, Grep, Glob, LS, and read-only shell);
- Write and Edit calls per trial;
- median main-agent turns per trial and mean thinking characters per turn;
- reflection markers (a regex over thinking text: "wait", "actually", "hmm", ...)
  per 1K thinking characters, and the share of turns with three or more;
- first grader stage from `verifier/test-stdout.txt`: full, deliverable
  written, no deliverable, other. The patterns in `stage()` are generic;
  adapt them to your grader's output format.

## audit

`audit/prompts/trajectory_audit.md` is a per-trajectory prompt template for an LLM judge: one run on one
task, placed on a four-stage ladder (oriented, diagnosed, executed, met the grader), with the first decisive
mistake, observable failure modes, and strict JSON output. Adapt the ladder to your tasks.

`audit/prompts/pairwise_judge.md` is a blind pairwise prompt: two attempts at
one task, order randomised and swapped, verdict as JSON, roll-up rule included.
