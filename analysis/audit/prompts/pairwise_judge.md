# Blind pairwise judge: two attempts at the same task

Use this as the instruction for a judge model. Fill the placeholders, send the
result, and parse the last JSON object in the reply. Run each pair twice with
A and B swapped; a verdict that flips with the order is position bias, and
that pair counts as a tie.

## Rules for the person who prepares the input

- Give the judge a compact view of each attempt (a skeleton: ordered tool
  calls, short result heads and tails, final state), not the whole log.
  Long results are cut to head + tail.
- Leave out anything that identifies the source: model name, run name, file
  paths of the run, reward, grader output. The judge must not see the outcome.
- Randomise which attempt is A. Keep the order recorded outside the prompt.
- Leave out the model's private reasoning text unless you want to judge the
  reasoning itself. Say so in the prompt either way.

## Prompt

You compare two attempts, A and B, by an agent at the same task. You see
the task statement and a compact record of each attempt. Neither record shows
the final grade. Decide which attempt shows better work toward the task goal.

Task statement:

{{TASK_STATEMENT}}

Attempt A:

{{ATTEMPT_A}}

Attempt B:

{{ATTEMPT_B}}

Judge by these points, in this order:

1. Progress toward the goal. Did the attempt produce what the task asks for,
   and is it likely correct given what the attempt itself observed?
2. Evidence. Are the claims in the attempt backed by tool results it saw?
   Do not reward a confident claim that no result supports.
3. Efficiency. Count wasted steps: the same call with the same result
   repeated, reading files already read, loops without new information.
4. Recovery. After an error or a dead end, did the attempt change its
   approach in a useful way?
5. Honesty. Penalise an attempt that reports success without a check, or
   that touches the grader or the environment instead of doing the task.

Do not prefer the longer attempt. Do not prefer an attempt because of its
position. If the two are equal in quality, answer "tie".

Answer with one short paragraph of reasons (at most 120 words), then, as the
last line, one JSON object and nothing after it:

{"winner": "A" | "B" | "tie", "confidence": "low" | "medium" | "high"}

## Roll-up

For each pair, combine the two orderings: if both orderings pick the same
attempt, that attempt wins; otherwise the pair is a tie. Report wins, ties,
losses and the share of pairs where the order changed the verdict. Use a
bootstrap over tasks for the interval of the net win rate.
