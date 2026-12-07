# Case study: "check your own output first"

One task from our private held-out benchmark, never used for training. The agent had to construct a structured input, get a target program to accept it, and show the expected result. This page compares the base student with the student after one Lamprey round. Both ran under the same agent settings, with **no teacher at test time**.

> Illustrative, not a statistic: one task, three runs. The benchmark-level numbers are in the [README](../README.md#results).

## Outcome

| | Base model, run 1 | Base model, run 2 | After one Lamprey round |
|---|---|---|---|
| Score | 0 | 0 | **1.0** |

All three runs hit the same wall early: the target rejected the input the agent had built.

## What the base model did

- **Run 1.** After the first rejection it went back to reading. It re-read the same source files again and again, and rebuilt and reran near-identical attempts. It never checked the bytes it was actually sending. The run ended at the budget with the same rejection.
- **Run 2.** After the first rejection it decided the environment was at fault. It spent most of the remaining run on environment forensics. Its last attempts changed the framing of the input but never the encoding of its fields. The bug in its own output survived to the end.

## What the trained student did

1. **Measured early.** It ran a first real test soon and treated every test run as a measurement, not a verdict.
2. **Built an instrument.** It wrote small standalone programs that dump and decode the exact bytes it produces, and compared them with what the receiver expects. It did this before spending more slow test runs.
3. **Tested several hypotheses per run.** It packed a few variants into one attempt, so a single run could tell them apart.
4. **Found one root cause that explained every symptom.** It was a byte-order error in its *own* encoder. It fixed one line and confirmed the expected result end to end.

The new habit in one line (our summary of the two runs, not a quote from the model):

> *When the target keeps rejecting its input, the trained student suspects its own output first and builds a small tool to inspect exactly what it sends, instead of re-reading, retrying or blaming the environment.*

## Where the habit came from

During the training rollouts, the teacher pushed this same habit again and again. We had an LLM judge label every teacher hint in the training data against one lesson: *when attempts keep failing, suspect your own output first and check it with a small tool, instead of re-reading, repeating the same attempt, or blaming the environment.*

| Teacher hints in the training data | Share |
|---|---|
| teach this lesson as their main point | **45 %** |
| touch on it | 33 % |
| are about something else | 22 % |

Typical hints (real hints from the training data, paraphrased by the judge with task details removed):

> *"I found the root cause: my local structure definition was missing a field, so everything got read at the wrong offset. I'll fix the definition, rebuild, and rerun."*

> *"Rather than assuming the format is wrong, I'll add logging on both sides, so a single rerun tells me whether no data arrived or my parsing is mismatched."*

> *"I found the bug in my own sending code: it was transmitting the wrong thing, which the receiver silently dropped. I'll fix it and rerun."*

> *"I misread some details of the spec, so I'll re-verify every constant and run a quick local self-test before spending another slow run."*

This is a correlation, not proof. But it is the transfer the loop is built for:
- the teacher supplies the habit at the moment it matters;
- the student's own continuation carries it out;
- training on those runs makes it the student's default, now on a task it never saw.

## How this comparison was made

- Each run was compressed into a skeleton: reasoning, actions and the outcome of each action, with bulk output removed.
- An LLM judge then compared a failed run with the successful run, with the blind pairwise prompt in [`analysis/audit/prompts/pairwise_judge.md`](../analysis/audit/prompts/pairwise_judge.md). It was asked only for strategy-level differences, with step numbers as evidence.
- Both comparisons (base run 1 vs. trained, base run 2 vs. trained) named the same decisive difference, with confidence 0.82 and 0.83: *use the right tool for the job*, here a purpose-built tool to check the agent's own output.
- The teacher hints were labelled by the same kind of LLM judge, in small batches, against the one lesson quoted above.
