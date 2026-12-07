<p align="center">
  <img src="docs/assets/logo.png" alt="Lamprey logo: a lamprey curled into a loop, latched onto its own tail" width="168">
</p>

<h1 align="center">Lamprey</h1>

<p align="center"><b>Teacher-guided on-policy self-improvement for coding agents</b></p>

<p align="center">A stronger model steps into your agent's runs at the moments that matter.<br>Your agent learns from what it did next. Then it goes again.</p>

<p align="center">
  <a href="#results">Results</a> •
  <a href="#a-sample-from-the-benchmark">Demo</a> •
  <a href="#how-it-works">How it works</a> •
  <a href="#quickstart">Quickstart</a> •
  <a href="docs/REUSE.md">Use it for your agent</a>
</p>

<p align="center">
  <img src="https://img.shields.io/badge/status-research%20preview-7c5cff" alt="status">
  <img src="https://img.shields.io/badge/training-on--policy%2C%20plain%20SFT-0d9488" alt="training">
  <img src="https://img.shields.io/badge/teacher-any%20chat%20API-1d1f2b" alt="teacher">
  <img src="https://img.shields.io/badge/27B%20%C3%97%20256K-one%208%C3%97H800%20node-1d1f2b" alt="scale">
</p>

---

**Lamprey** is a self-improvement loop for tool-using coding agents.

- **The student does the work.** It runs real tasks in sandboxes.
- **A teacher latches on.** A stronger model watches the run. Only when the run is about to go wrong does it whisper a short hint, written as the student's own next thought.
- **The student finishes on its own.** It picks up the hint and chooses every action itself.
- **Those runs become plain SFT data.** They are almost entirely the student's own tokens. The improved student goes back out for the next round.

You get on-policy learning with nothing but supervised fine-tuning. No reward model, no RL stack, no teacher logits: the teacher can be any chat API.

## Results

<p align="center"><img src="docs/assets/results-gain.png" alt="Results on our private held-out benchmark: +17 points with the teacher in the loop; +6 points after one Lamprey round, with no teacher at test time" width="100%"></p>

Same 27B student, same held-out tasks. After one round of plain SFT on its own teacher-guided runs, part of the teacher's gain stays with the student, with no teacher at test time.

### A sample from the benchmark

<p align="center"><img src="docs/assets/sample-case.png" alt="Case study: on a held-out task the base model rereads and retries until its budget runs out; after one Lamprey round the student builds a tool to inspect its own output, finds a bug in its own encoder and solves the task. Nearly half of the teacher hints in the training data push this habit." width="100%"></p>

The full write-up is in [examples/case-study.md](examples/case-study.md).

## How it works

<p align="center"><img src="docs/assets/pipeline.png" alt="The Lamprey loop: (1) rollout through the Lamprey proxy, (2) the teacher steps in every N turns with a hint in the student's voice, (3) the exact turns are recorded as mostly student tokens plus a teacher hint span, (4) plain SFT gives the next student, which rolls out again" width="100%"></p>

| | Why it matters |
|---|---|
| **On-policy by construction** | The student writes almost every token, so the data looks like the student's own behaviour, not another model's style. |
| **Help only where it changes the outcome** | The teacher reviews the run every N turns and stays silent unless the student is stuck or drifting. |
| **Black-box teacher** | The teacher needs no logits, no shared tokenizer and no fine-tuning access. Any stronger model behind an API works. |
| **Zero change to your agent** | Lamprey is a transparent proxy on the model API. Claude Code, or any Anthropic-API agent, runs unmodified. |

## Quickstart

```bash
# 1. put the proxy between your agent and the student (vLLM), with a teacher attached
python -m teacher_proxy --config proxy.json          # see proxy/README.md for the config

# 2. run tasks through it; every model call is recorded exactly as the student saw it
bash rollout/run.sh                                   # see rollout/README.md

# 3. turn the recorded runs into SFT samples and train the next student
python data/build_sft.py --samples runs/<run>/proxy-logs/samples.jsonl --tokenizer <student> --out sft-data
bash train/sft/train.sh                               # see train/README.md
```

## What's inside

| | |
|---|---|
| [`proxy/`](proxy/) | The teacher-in-the-loop proxy: holds a turn, asks the teacher, lets the student continue from the hint, and fails open on any problem. 250+ tests. |
| [`rollout/`](rollout/) | A minimal batch runner for sandboxed tasks (harbor format), with grader protection. |
| [`data/`](data/) | Recorded calls → token-exact SFT samples, with the teacher's words marked as their own span. |
| [`train/`](train/) | Full-parameter SFT on slime / Megatron. **27B at 256K context on a single 8×H800 node** ([how](docs/ENGINEERING.md)). |
| [`analysis/`](analysis/) | Paired run comparison, behaviour metrics, and LLM audit / pairwise-judge prompts. |

Docs: [design](docs/DESIGN.md) · [engineering](docs/ENGINEERING.md) · [reuse for your own agent and tasks](docs/REUSE.md)

## Why "Lamprey"?

A lamprey latches onto a much larger fish and travels with it. Here the small model latches onto a big one, just long enough to learn the way.

## Status

Research preview; interfaces may change. Not affiliated with the makers of the models or tools named here.
