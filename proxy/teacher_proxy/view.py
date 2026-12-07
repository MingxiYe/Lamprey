"""Compact, bounded text views for the teacher, built only from what the student saw (the held request) and
the student's held turn. Recent turns keep more detail than old ones; repeated commands and tool errors are
summarised because they are the cheapest signals of the loop / stall patterns."""
from __future__ import annotations

import json
from collections import Counter


def _clip(text: str, head: int, tail: int = 0) -> str:
    text = text or ""
    if len(text) <= head + tail + 20:
        return text
    return text[:head] + f" …[{len(text) - head - tail} chars]… " + (text[-tail:] if tail else "")


def _text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(c.get("text", "") if isinstance(c, dict) else str(c) for c in content)
    return "" if content is None else str(content)


def _action(name: str, inp, limit: int) -> str:
    if isinstance(inp, dict) and set(inp) & {"command", "file_path", "pattern", "path"}:
        main = inp.get("command") or inp.get("file_path") or inp.get("pattern") or inp.get("path")
        rest = {k: v for k, v in inp.items() if k not in ("command", "file_path", "pattern", "path", "description")}
        return f"{name}: {_clip(str(main), limit)}" + (f" {_clip(json.dumps(rest, ensure_ascii=False), 200)}" if rest else "")
    return f"{name}: {_clip(json.dumps(inp, ensure_ascii=False), limit)}"


def _turns(body: dict) -> tuple[str, list[dict]]:
    """Split the history into the task text and a list of {thinking, text, actions[(name, input, id)], results{id: (text, err)}}."""
    task, turns = "", []
    for m in body.get("messages") or []:
        content = m.get("content")
        blocks = content if isinstance(content, list) else [{"type": "text", "text": content or ""}]
        if m.get("role") == "assistant":
            t = {"thinking": "", "text": "", "actions": [], "results": {}}
            for b in blocks:
                if b.get("type") == "thinking":
                    t["thinking"] += b.get("thinking", "")
                elif b.get("type") == "text":
                    t["text"] += b.get("text", "")
                elif b.get("type") == "tool_use":
                    t["actions"].append((b.get("name", "?"), b.get("input"), b.get("id")))
            turns.append(t)
        else:
            for b in blocks:
                if b.get("type") == "tool_result" and turns:
                    turns[-1]["results"][b.get("tool_use_id")] = (_text_of(b.get("content")), bool(b.get("is_error")))
                elif b.get("type") == "text" and not turns and not task:
                    task = b.get("text", "")
    return task, turns


def history_view(body: dict, max_chars: int) -> str:
    task, turns = _turns(body)
    cmds = Counter()
    errors = 0
    for t in turns:
        for name, inp, aid in t["actions"]:
            if name == "Bash" and isinstance(inp, dict):
                cmds[" ".join(str(inp.get("command", "")).split())[:160]] += 1
            if t["results"].get(aid, ("", False))[1]:
                errors += 1

    def render(t: dict, n: int, detail: bool) -> str:
        lines = [f"[turn {n}]"]
        if t["thinking"] and detail:
            lines.append("  think: " + _clip(" ".join(t["thinking"].split()), 400, 250))
        if t["text"].strip():
            lines.append("  says: " + _clip(" ".join(t["text"].split()), 300 if detail else 120))
        for name, inp, aid in t["actions"]:
            lines.append("  do: " + _action(name, inp, 400 if detail else 150))
            res, err = t["results"].get(aid, ("", False))
            if res or err:
                lines.append(f"  {'ERROR' if err else 'got'}: " + _clip(" ".join(res.split()), 500 if detail else 150,
                                                                          300 if detail else 0))
        return "\n".join(lines)

    head = "TASK:\n" + _clip(task, 2500, 500)
    signals = [f"turns so far: {len(turns)}", f"tool errors: {errors}"]
    reps = [(c, k) for c, k in cmds.items() if k >= 3]
    if reps:
        signals.append("repeated commands: " + "; ".join(f"`{_clip(c, 100)}` x{k}" for c, k in sorted(reps, key=lambda x: -x[1])[:5]))
    tail = "SIGNALS: " + " | ".join(signals)
    budget = max_chars - len(head) - len(tail) - 200
    # newest turns first with detail; older turns compact; stop when the budget runs out
    parts, used = [], 0
    for idx in range(len(turns) - 1, -1, -1):
        block = render(turns[idx], idx + 1, detail=len(turns) - idx <= 12)
        if used + len(block) > budget:
            parts.append(f"[turns 1-{idx + 1} omitted]")
            break
        parts.append(block)
        used += len(block) + 1
    return head + "\n\nTRAJECTORY (oldest first):\n" + "\n".join(reversed(parts)) + "\n\n" + tail


THINKING_WINDOW = 8000   # the teacher sees the last this-many characters of the held turn's thinking


def current_turn(message: dict, max_thinking_chars: int = THINKING_WINDOW) -> tuple[str, str]:
    """(thinking, proposed action) of the held turn, for the teacher prompt."""
    thinking = "".join(b.get("thinking", "") for b in message.get("content") or [] if b.get("type") == "thinking")
    if len(thinking) > max_thinking_chars:
        thinking = f"…[{len(thinking) - max_thinking_chars} earlier chars]… " + thinking[-max_thinking_chars:]
    acts = []
    for b in message.get("content") or []:
        if b.get("type") == "tool_use":   # the draft action in full (cap near 20K head+tail), like the history turns
            acts.append(f"{b.get('name', '?')}: " + _clip(json.dumps(b.get("input", b.get("input_raw")), ensure_ascii=False), 18000, 2000))
        elif b.get("type") == "text" and b.get("text", "").strip():
            acts.append("says: " + _clip(b["text"], 1500))
    return thinking, "\n".join(acts) or "(no action — the turn ends without a tool call)"


# --- v2: the run shown to the teacher as a conversation, structure kept ------------------------------
# The teacher is placed where the student is: it receives the run as real messages (one assistant message per student
# turn, one user message per tool result, compaction marked), not a flattened blob. This keeps the student's own
# trajectory structure. The student's real turns are never changed; this is a read-only rendering for the teacher.

COMPACTION_NOTE = ("[the student's context was compacted here — from this point the student itself works from a summary "
                   "of everything above plus the later turns; what it can no longer see is still above in this transcript]")


def task_text(body: dict) -> str:
    """The text of the first user message: the task as Claude Code gave it at the start (system reminders included)."""
    msgs = body.get("messages") or []
    if not msgs or not isinstance(msgs[0], dict) or msgs[0].get("role") != "user":
        return ""
    return _text_of(msgs[0].get("content"))


def system_text(body: dict) -> str:
    """The student's own system prompt (Claude Code harness instructions, tool rules, the task's CLAUDE.md). It is a
    string or a list of text blocks; tool JSON schemas are a separate `tools` field, not here."""
    return _text_of(body.get("system"))


def _turn_text(m: dict, n: int) -> str:
    """One student turn rendered as readable text, keeping its parts (thinking, what it said, the tool call)."""
    blocks = m.get("content") if isinstance(m.get("content"), list) else [{"type": "text", "text": m.get("content") or ""}]
    out = [f"(student turn {n})"]
    for b in blocks:
        if not isinstance(b, dict):
            continue
        t = b.get("type")
        if t == "thinking" and b.get("thinking"):
            out.append("thinking: " + b["thinking"])
        elif t == "text" and (b.get("text") or "").strip():
            out.append("says: " + b["text"].strip())
        elif t == "tool_use":
            out.append(f"action — {b.get('name', '?')}: " + json.dumps(b.get("input"), ensure_ascii=False))
    return "\n".join(out)


def _result_text(m: dict) -> str:
    blocks = m.get("content") if isinstance(m.get("content"), list) else [{"type": "text", "text": m.get("content") or ""}]
    out = []
    for b in blocks:
        if not isinstance(b, dict):
            continue
        if b.get("type") == "tool_result":
            out.append(("tool error: " if b.get("is_error") else "tool result: ") + _text_of(b.get("content")))
        elif b.get("type") == "text" and (b.get("text") or "").strip():
            out.append(b["text"].strip())
    return "\n".join(out) or "(no output)"


def transcript_messages(task: str, archive: list, mask, max_chars: int,
                        student_system: str = "", student_tools: list | None = None,
                        interventions: list | None = None) -> list:
    """The run as a conversation for the teacher: a framing user message with the student's own instructions and tool
    list, then [user task, assistant turn, user result, ...], every text masked. Structure is preserved (one message
    per turn). Where the teacher nudged the student earlier, that reflection sits inside a turn's thinking and is
    wrapped `[earlier nudge Lk: ...]` so the teacher can tell its own words from the student's. Over max_chars the
    middle turns are dropped (head and tail kept), with a note. Role turns stay paired so the conversation stays valid."""
    msgs = []
    if student_system or student_tools:
        frame = ("THE STUDENT'S OWN INSTRUCTIONS (its system prompt — the harness, the task's rules, how to deliver):\n"
                 + (mask(student_system) or "(none)")
                 + "\n\nTOOLS THE STUDENT CAN CALL: " + (", ".join(student_tools) if student_tools else "(not shown)")
                 + "\n\nIts run on the task follows, as the conversation it worked through.")
        msgs.append({"role": "user", "content": [{"type": "text", "text": frame}]})
    msgs.append({"role": "user", "content": [{"type": "text", "text": mask(task or "(task text unavailable)")}]})
    n = 0
    for item in archive:
        if item.get("compacted"):
            msgs.append({"role": "user", "content": [{"type": "text", "text": COMPACTION_NOTE}]})
        elif item.get("role") == "assistant":
            n += 1
            text = _turn_text(item, n)
            for itv in interventions or []:               # mark where a nudge of ours was spliced into this turn
                r = itv.get("reflection")
                if r and r in text:
                    text = text.replace(r, f"[earlier nudge {itv.get('level') or '?'}: {r}]")
            msgs.append({"role": "assistant", "content": [{"type": "text", "text": mask(text)}]})
        else:
            msgs.append({"role": "user", "content": [{"type": "text", "text": mask(_result_text(item))}]})
    glen = lambda m: len(m["content"][0]["text"])
    total = sum(glen(m) for m in msgs)
    if total <= max_chars:
        return msgs
    # always keep the fixed lead (the frame, if any, and the task), then the first ~15% of turns and the most recent
    # turns; drop whole turns from the middle. The teacher's notes carry what is dropped.
    n_fixed = 1 + (1 if (student_system or student_tools) else 0)   # task, plus the frame message when present
    head, i = list(msgs[:n_fixed]), n_fixed
    head_budget = int(max_chars * 0.15)
    used = 0
    while i < len(msgs) and used + glen(msgs[i]) <= head_budget:
        head.append(msgs[i]); used += glen(msgs[i]); i += 1
    tail, used, j = [], 0, len(msgs) - 1
    while j >= i and used + glen(msgs[j]) <= max_chars - head_budget - sum(glen(m) for m in msgs[:n_fixed]) - 300:
        tail.append(msgs[j]); used += glen(msgs[j]); j -= 1
    if j < i:
        return head + list(reversed(tail))
    dropped = sum(1 for m in msgs[i:j + 1] if m["role"] == "assistant")
    note = {"role": "user", "content": [{"type": "text",
            "text": f"[{dropped} student turns from the middle of the run left out here for length]"}]}
    return head + [note] + list(reversed(tail))
