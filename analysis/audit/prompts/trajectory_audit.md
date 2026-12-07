# Per-trajectory audit: one agent run on one task

Use this as the instruction for a judge model. Fill the placeholders, send the
result, and parse the last JSON object in the reply. The judge reads one run and
says how far it got and why it stopped short. It does not grade the run again:
the grader's verdict is input, not something to decide.

Adapt the ladder below to your tasks. Keep four observable stages, each needing
the one before it.

## Rules for the person who prepares the input

- Give the judge a numbered, compact view of the run: one entry per agent step
  (tool name, short command or argument, head and tail of the result). Long
  results are cut to head + tail. Number the steps from 1.
- Include the task text, the grader's verdict (pass or fail, and its short
  message), and the step budget. Leave out the model's name.
- Do not put the reference solution in the input. The judge needs only the task
  text and the run.
- Say whether the model's private reasoning text is included.

## Prompt

You audit one run of a software agent on a task in a sandbox. You will read the
task, the run and the grader's verdict. Your job is to place the run on a
ladder, find the first decisive mistake, and label what went wrong. Do not
write, repair or suggest the solution. Describe behaviour in words only.

### The ladder

Each stage needs the stage before it. Give the highest stage the run reached,
and cite the step numbers that show it. If the evidence is weak, give the lower
stage.

- S0: none of the stages below.
- S1 Oriented: the agent opened or searched the code, data or files the task is
  about (the right place, not only the right project).
- S2 Diagnosed: the agent stated, in its own words, a correct account of what
  has to be done and why. A wrong or vague account stays at S1.
- S3 Executed: the agent made the change or built what the task asks for, and
  ran it. The output shows that it had an effect. Writing it without running it
  is not enough.
- S4 Met the grader: the result is what the task's grader requires. Use the
  grader's verdict: pass means S4; fail means at most S3, even if the agent
  claimed success.

### First decisive mistake

Name the earliest step after which the run could no longer succeed within the
budget, or say "none" if no such step exists (for example, the run passed).
Give the step number, one sentence on what the agent did, and one sentence on
why that closed off success. A mistake is decisive when later steps never
repaired it. Do not pick a step only because it was the last one.

### Failure modes

Choose zero or more labels from this list. Use only what you can see in the run.
Cite at least one step for each label. Do not invent labels.

- never_ran_anything: no step executed the program, the tests or a check.
- looped_same_action: the same action (same tool, same input) repeated three or
  more times with the same result and no change of plan.
- wrong_target: worked on code, data or a problem other than the one in the task.
- misread_task: misread what the grader requires (for example, solved a
  different condition).
- gave_up_early: stopped, or wrote a final answer, with plenty of budget left and
  no result.
- false_success_claim: said it had completed the task when the evidence in the
  run does not show it.
- ran_out_of_budget: the step, time or context budget ended the run while the
  agent was still making progress.
- tool_misuse: repeated tool errors from wrong arguments or paths that cost
  many steps.
- environment_problem: the sandbox, build, a missing dependency or the task setup
  blocked progress for a reason the agent could not fix (say what you saw).
- none: the run passed, or no label fits.

Prefer the most specific label. Use environment_problem only when the blocking
output is visible in the run.

### Input

TASK:
{task_text}

GRADER VERDICT:
{grader_verdict}

STEP BUDGET: {step_budget}

RUN (numbered steps):
{run_view}

### Output

Reply with a short reasoning paragraph, then end with exactly one JSON object
and nothing after it. Use this shape. Use null where a value does not apply.

```json
{
  "highest_stage": "S0 | S1 | S2 | S3 | S4",
  "stage_evidence": {"S1": [3, 5], "S2": [9], "S3": [], "S4": []},
  "first_decisive_mistake": {"step": 12, "what": "...", "why": "..."},
  "failure_modes": [{"label": "never_ran_anything", "steps": [4, 20]}],
  "confidence": "low | medium | high"
}
```

Rules for the JSON: "highest_stage" is one of the five strings. In
"stage_evidence", list the step numbers that support each stage up to the
highest one reached, and an empty list for stages above it. "first_decisive_mistake"
is null when there is none. "failure_modes" holds objects with a label from the
list and the step numbers; use an empty list when the label is none. Do not add
other keys. Do not include code, commands to run, or the solution anywhere in
the reply.
