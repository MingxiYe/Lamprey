# data: recorded runs → SFT samples

`build_sft.py` turns the proxy's `samples.jsonl` (written with `record_samples: true`) into token-level SFT samples.

For each recorded model call it:
1. converts the request exactly as vLLM's Anthropic endpoint does, and renders it with the student's chat template;
2. appends the turn the agent actually received (thinking, text, tool calls);
3. tokenizes it and marks the reply as typed spans: `reply`, and `reflection` for the teacher's words inside the thinking.

```bash
python data/build_sft.py \
  --samples runs/<run>/proxy-logs/samples.jsonl \
  --results runs/<run>/results.jsonl \
  --tokenizer /path/to/student \
  --kinds main,sub \
  --weight reply=1 --weight reflection=1 \
  --max-tokens 262144 \
  --out sft-data
```

Output: `sft-data/samples/<id>.json` with `{"input_ids": [...], "spans": [[start, end, weight, kind], ...]}`, plus `sft-data/index.jsonl`. The trainer in [`../train/`](../train/) reads this format directly.

| Option | Effect |
|---|---|
| `--results`, `--min-reward` | keep calls from trials that reached at least this reward |
| `--max-per-task` | cap the trials used per task |
| `--kinds` | `main`, `sub` or both |
| `--weight KIND=W` | loss weight per span kind; `0` leaves the span unsupervised |
| `--max-tokens` | drop longer samples |

Test (needs a Qwen-style tokenizer): `LAMPREY_TEST_TOKENIZER=/path/to/student python -m unittest data/test_build_sft.py`.
