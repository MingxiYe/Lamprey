#!/usr/bin/env python3
"""Rollout records -> SFT samples for train/sft.

Input: the teacher proxy's samples.jsonl (proxy config `record_samples: true`), one line per model call:
  trial, kind ("main" | "sub"), turn, delivered, reflection_span ([start, end] code-point offsets of the teacher's
  reflection inside the delivered thinking, or null), request (the Anthropic /v1/messages body the student saw) and
  response (the message the agent received).
Optionally the runs' results.jsonl files, to keep only trials whose reward reaches --min-reward and to cap the number
of trials per task.

Output: OUT/samples/<id>.json = {"input_ids": [...], "spans": [[start, end, weight, kind], ...]} and OUT/index.jsonl
(one line per sample), the format train/sft reads through make_prompts.py. One sample is one model call: the rendered
request is the context, the delivered reply is supervised. A reply that carries a teacher reflection is split into
spans of kind "reply" and "reflection", so each kind can get its own weight (--weight KIND=W; every kind defaults to 1,
weight 0 leaves a span unsupervised).

Rendering: the request is converted with the proxy's own converter (the conversion vLLM applies to /v1/messages) and
rendered with the student's chat template through its Hugging Face tokenizer, so the context matches what the model
server saw. Check a few samples against the server's /v1/chat/completions/render before a large build.

  python3 data/build_sft.py --samples LOGDIR/samples.jsonl --results RUN/results.jsonl --min-reward 1 \
      --tokenizer /path/to/student-model --out /path/to/sft-data
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "proxy"))
from teacher_proxy.convert import anthropic_to_chat  # noqa: E402


def assistant_message(response: dict) -> dict:
    """The delivered Anthropic message as a chat-format assistant message (reasoning, content, tool calls)."""
    thinking, text, calls = [], [], []
    for b in response.get("content") or []:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "thinking" and b.get("thinking") is not None:
            thinking.append(b["thinking"])
        elif b.get("type") == "text":
            text.append(b.get("text") or "")
        elif b.get("type") == "tool_use":
            calls.append({"id": b.get("id"), "type": "function",
                          "function": {"name": b.get("name"), "arguments": json.dumps(b.get("input") or {},
                                                                                     ensure_ascii=False)}})
    msg: dict = {"role": "assistant", "content": "".join(text)}
    if thinking:
        msg["reasoning"] = msg["reasoning_content"] = "".join(thinking)
    if calls:
        msg["tool_calls"] = calls
    return msg


def _for_template(messages: list[dict]) -> list[dict]:
    """What the model server does before it applies the chat template: tool-call arguments become objects (templates
    iterate them as a mapping), and past reasoning is offered under both names templates use."""
    out = []
    for m in messages:
        if m.get("role") == "assistant":
            m = dict(m)
            if "reasoning" in m and "reasoning_content" not in m:
                m["reasoning_content"] = m["reasoning"]
            if m.get("tool_calls"):
                calls = []
                for c in m["tool_calls"]:
                    fn = dict(c.get("function") or {})
                    if isinstance(fn.get("arguments"), str):
                        try:
                            fn["arguments"] = json.loads(fn["arguments"])
                        except ValueError:
                            pass
                    calls.append({**c, "function": fn})
                m["tool_calls"] = calls
        out.append(m)
    return out


def render(tokenizer, request: dict, response: dict) -> tuple[str, str, str]:
    """(prompt text, full text, delivered thinking) for one model call."""
    chat = anthropic_to_chat(request)
    messages = _for_template(chat["messages"])
    tools = chat.get("tools")
    kwargs = dict(chat.get("chat_template_kwargs") or {})
    prompt = tokenizer.apply_chat_template(messages, tools=tools, tokenize=False, add_generation_prompt=True, **kwargs)
    reply = assistant_message(response)
    full = tokenizer.apply_chat_template(messages + _for_template([reply]), tools=tools, tokenize=False, **kwargs)
    return prompt, full, reply.get("reasoning", "")


def token_index(offsets: list[tuple[int, int]], char: int) -> int:
    """Index of the first token that ends after `char` (len(offsets) if none)."""
    for i, (_, end) in enumerate(offsets):
        if end > char:
            return i
    return len(offsets)


def build_sample(tokenizer, rec: dict, weights: dict[str, float]) -> dict | None:
    prompt, full, thinking = render(tokenizer, rec["request"], rec["response"])
    if not full.startswith(prompt):
        n = 0
        while n < min(len(prompt), len(full)) and prompt[n] == full[n]:
            n += 1
        prompt = full[:n]                       # the template rewrote the end of the prompt: train from where they part
    enc = tokenizer(full, add_special_tokens=False, return_offsets_mapping=True)
    ids, offsets = list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]
    start = token_index(offsets, len(prompt) - 1) + 1 if prompt else 0
    if start >= len(ids):
        return None
    cuts = [(start, "reply")]
    span = rec.get("reflection_span")
    if span and thinking:
        base = full.find(thinking, len(prompt))
        if base >= 0:
            a, b = token_index(offsets, base + span[0]), token_index(offsets, base + span[1] - 1) + 1
            if start <= a < b <= len(ids):
                cuts += [(a, "reflection"), (b, "reply")]
    spans = []
    for (s, kind), nxt in zip(cuts, [c[0] for c in cuts[1:]] + [len(ids)]):
        if nxt > s:
            spans.append([s, nxt, float(weights.get(kind, 1.0)), kind])
    return {"input_ids": ids, "spans": spans}


def load_results(paths: list[str]) -> dict[str, dict]:
    """trial name -> results row (last row wins)."""
    rows: dict[str, dict] = {}
    for p in paths:
        for line in open(p, encoding="utf-8"):
            r = json.loads(line)
            if r.get("trial_name"):
                rows[r["trial_name"]] = r
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--samples", action="append", required=True, help="proxy samples.jsonl (repeatable)")
    ap.add_argument("--results", action="append", default=[], help="run results.jsonl (repeatable)")
    ap.add_argument("--min-reward", type=float, help="keep trials whose reward is at least this (needs --results)")
    ap.add_argument("--max-per-task", type=int, help="at most this many trials per task (needs --results)")
    ap.add_argument("--kinds", default="main,sub", help="call kinds to keep (default: main,sub)")
    ap.add_argument("--weight", action="append", default=[], help="KIND=W, e.g. reflection=1 (default 1 for every kind)")
    ap.add_argument("--max-tokens", type=int, help="skip samples longer than this")
    ap.add_argument("--tokenizer", required=True, help="student model directory (chat template + tokenizer)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    weights = {k: float(v) for k, v in (w.split("=", 1) for w in args.weight)}
    kinds = set(args.kinds.split(","))
    results = load_results(args.results)
    if (args.min_reward is not None or args.max_per_task) and not results:
        ap.error("--min-reward / --max-per-task need --results")

    keep_trials: set[str] | None = None
    if results:
        per_task: dict[str, list[str]] = defaultdict(list)
        for trial, r in results.items():
            if not r.get("valid", True):
                continue
            if args.min_reward is not None and (r.get("reward") is None or r["reward"] < args.min_reward):
                continue
            per_task[r.get("task", trial)].append(trial)
        keep_trials = {t for trials in per_task.values() for t in sorted(trials)[:args.max_per_task or None]}

    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    out = Path(args.out)
    (out / "samples").mkdir(parents=True, exist_ok=False)
    seen: set[str] = set()
    counts: dict[str, int] = defaultdict(int)
    with open(out / "index.jsonl", "w", encoding="utf-8") as index:
        for path in args.samples:
            for line in open(path, encoding="utf-8"):
                rec = json.loads(line)
                if rec.get("kind") not in kinds or (keep_trials is not None and rec.get("trial") not in keep_trials):
                    counts["filtered"] += 1
                    continue
                key = hashlib.sha256(json.dumps([rec["request"], rec["response"]], sort_keys=True).encode()).hexdigest()
                if key in seen:                 # a retried call delivered twice
                    counts["duplicate"] += 1
                    continue
                seen.add(key)
                try:
                    sample = build_sample(tokenizer, rec, weights)
                except ValueError as ex:
                    counts["unrenderable"] += 1
                    print(f"skip {rec.get('trial')} turn {rec.get('turn')}: {ex}", file=sys.stderr)
                    continue
                if sample is None or (args.max_tokens and len(sample["input_ids"]) > args.max_tokens):
                    counts["empty_or_too_long"] += 1
                    continue
                sid = f"{len(seen):07d}"
                (out / "samples" / f"{sid}.json").write_text(json.dumps(sample))
                trained = sum(e - s for s, e, w, _ in sample["spans"] if w > 0)
                index.write(json.dumps({"sample": f"samples/{sid}.json", "trial": rec.get("trial"),
                                        "task": (results.get(rec.get("trial")) or {}).get("task"),
                                        "kind": rec.get("kind"), "turn": rec.get("turn"),
                                        "tokens": len(sample["input_ids"]), "trained_tokens": trained,
                                        "kinds": sorted({k for *_, k in sample["spans"]})}) + "\n")
                counts["written"] += 1
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
