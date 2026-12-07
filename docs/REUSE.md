# Reusing Lamprey for your own agent and tasks

The pipeline is target-agnostic: code repair, security tasks, data analysis, teaching an agent to use a new tool. You change the tasks, the teacher's instructions and a few data options. The machinery stays the same.

## 1. Tasks

Use the harbor task format: an instruction, a Docker environment, and a grader that writes a reward in [0, 1].
- Make the grader impossible to game from inside the sandbox. `rollout/harbor_guard.py` stops the agent and locks the grading directory before grading.
- Keep a held-out task set that never feeds training. Split by **task**, not by trajectory.

## 2. Models

| Role | Requirement |
|---|---|
| Student | served by vLLM with the Anthropic `/v1/messages` endpoint, its tool-call and reasoning parsers, and the render and completions endpoints (used for regeneration) |
| Teacher | any Anthropic- or OpenAI-compatible endpoint; a reasoning model works best |

**Measure the teacher's lift before anything else.** Run a small pilot of the same tasks with the student alone and with the teacher (`mode: "on"`).
- If the teacher does not raise the solve rate, its reflections will not make useful training data.
- This happens when the student is already about as strong as the teacher.
- `mode: "dry"` lets you read the teacher's verdicts without changing any run.

## 3. The teacher's instructions

`proxy/prompts/` holds the system prompt. For a new domain, change:
- **what "stuck" means for your tasks** (the signals the teacher should look for);
- **what a good next move looks like**, at the level of strategy;
- **the reflection's voice:** first person, short, no answers handed over. The student must still find the solution itself.

Then tune the cadence (`review_every`), the view (`compact` for cheap reviews, `full` for long runs with compaction) and the timing limits.

For a **tool-use target**, give the agent the new tools and teach the teacher's prompt *when* each tool pays off. The student's own tool calls become the training signal. The teacher only nudges; it never calls tools.

## 4. Rollouts

Run batches through the proxy with `record_samples: true` (`rollout/README.md`). Every model call is recorded with the exact request and the turn the agent received.

## 5. Data

`data/build_sft.py` turns recorded calls into samples. The choices are yours:

| Option | Effect |
|---|---|
| `--results` + `--min-reward` | keep calls from trials that reached a reward |
| `--max-per-task` | cap trials per task, so easy tasks don't dominate |
| `--kinds main,sub` | main-agent and/or sub-agent calls |
| `--weight KIND=W` | weight per span kind (`reply`, `reflection`); `0` leaves a span unsupervised |
| `--max-tokens` | drop samples longer than your training length |

Check a few samples against the server's `/v1/chat/completions/render` before a large build.

## 6. Training

`train/sft/train.sh` inside a slime container (`train/README.md`).
- Set the learning rate, the number of steps and the samples per step for your data. There is no default learning rate on purpose.
- Use `plan_steps.py` when samples are long and memory is tight.

## 7. Evaluation

Use the held-out tasks, with the same agent settings as the rollouts.
- `analysis/traj_stats` gives paired per-task comparisons with standard errors, plus behaviour metrics.
- Look at both: a model can gain on score while its behaviour drifts, or the reverse.
- `analysis/audit/prompts/` has prompts for per-trajectory audits and blind pairwise comparison by an LLM judge.
