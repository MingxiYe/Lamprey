# Design: the teacher-in-the-loop proxy

## 1. Goal

Agents fail most often because of behaviour, not because a task is beyond them: they read too long without testing, loop on the same action, pick the wrong target, or give up early. A stronger model can often see the mistake at a glance. Lamprey lets that stronger model step in **at the moment the student is about to go wrong**, in a way that keeps the run the student's own:

| Use | What you get |
|---|---|
| Measure the capability boundary | Per task: does the student solve it alone, with a nudge, or not at all? |
| Generate training data | Trajectories that are mostly the student's own tokens, with help only at decision points |

## 2. Architecture

```
agent (Claude Code or any Anthropic-API client)
   │  POST /t/<trial>/v1/messages          (one listener per student server)
   ▼
Lamprey proxy ──────────────► student model server (vLLM: /v1/messages, /v1/chat/completions/render, /v1/completions)
   │   ▲
   │   └── reflection (verdict JSON)
   ▼
teacher model (any Anthropic- or OpenAI-compatible endpoint)
```

- **Listeners.** One per upstream student server, so a pool of servers can be used without a load balancer.
- **Routing.**
  - `v1/messages` calls with tools from the main agent are candidates for review.
  - Sub-agent calls (header `x-claude-code-agent-id`), tool-less utility calls and every other path are passed through.
- **Per-trial auth.** Each trial gets a token derived from a server-side secret. The sandbox never sees the model server's API key, and a token only works for its own trial.

## 3. A reviewed turn

1. **Due?** Main-agent turns are counted per trial; retries of the same request reuse its index. Every `review_every` turns, a streaming turn is *held*.
2. **Hold.** The proxy collects the student's streamed reply. It sends SSE keep-alive comments so the agent and any egress sidecar don't time out. If the generation is too long to leave time for review (`review_reserve_s`), it is piped through unreviewed.
3. **Review.** The teacher receives the run and the student's draft for this turn: its thinking and the action it is about to take.
   - `view: "compact"`: a recent window of the run, size-bounded.
   - `view: "full"`: the whole run as a conversation, aware of context compaction, with the teacher's own earlier reflections marked.
   - Secrets are masked before anything reaches the teacher.
4. **Verdict.** The teacher returns JSON:
   - whether the student is stuck or off track, and how strongly to intervene;
   - a short **reflection written in the student's first person**;
   - optionally a `cut_after` snippet: the sentence after which the student's own thinking went wrong.
5. **Regenerate** (`regen: "continue"`):
   - The proxy keeps the student's thinking, up to `cut_after` if given, and appends the reflection.
   - It re-renders the student's *own* request through the server's render endpoint, so the prompt is token-identical to what the student saw.
   - It asks the student to **continue** from thinking + reflection.
   - The continuation is parsed (closing the reasoning, tool calls via the model's tool-call format) and validated: well-formed content and tool calls that match the tool schemas.
   - Alternatives: `close_think` (the proxy closes the reasoning itself), or `api` (no render endpoint, for students behind a plain gateway).
6. **Deliver.** Exactly one ordinary assistant turn goes back to the agent, reusing the original message id. If anything failed (teacher error or timeout, invalid regeneration, the deadline), the **original** turn is released instead.

## 4. Failure policy: fail open, always

- **Teacher calls:** fast, transient errors are retried within the review's deadline. A circuit breaker pauses reviews after repeated failures.
- **Deadline:** a held turn is always released before `hold_deadline_s`.
- **Bad regeneration:** the original turn is delivered and the reason is logged.
- **Logging:** a logging failure never blocks a delivery.

## 5. Isolation

`proxy/deploy/proxy_address.sh` gives the proxy a dedicated host-local address and firewall rules. Sandboxed task containers can then reach the proxy ports and nothing else on the host. Its `check` mode verifies this from a throw-away container.

## 6. Records

| File | One line per | Contents |
|---|---|---|
| `calls.jsonl` | proxied request | trial, kind (main / sub / utility / other), turn, status, bytes, latency |
| `reviews.jsonl` | held turn | verdict, teacher prompt, regeneration details, what was delivered |
| `samples.jsonl` (opt-in) | main / sub-agent model call | the exact request, the delivered turn, the reflection's position inside it |

All files are created with owner-only permissions on the proxy host.

## 7. Main configuration keys

| Key | Meaning |
|---|---|
| `mode` | `off` (pass-through), `dry` (review and log, always release the original), `on` |
| `review_every` | review one main-agent turn every N |
| `regen` | `continue`, `close_think` or `api` |
| `teacher.{url, model, api, view, timeout_s, retries}` | teacher endpoint and behaviour |
| `hold_deadline_s`, `review_reserve_s`, `keepalive_s` | timing of held turns |
| `max_reflection_chars`, `view_max_chars`, `teacher.transcript_max_chars` | size limits |
| `record_samples` | write `samples.jsonl` for SFT |
