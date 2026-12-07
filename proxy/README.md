# proxy: the teacher in the loop

A transparent proxy for the Anthropic Messages API. It sits between an agent (Claude Code or any Anthropic-API client) and the student's vLLM server.

- **Normal turns** pass through byte for byte.
- **Every `review_every` main-agent turns**, it holds the student's reply and asks the teacher to review the run.
- **When the teacher intervenes**, the student continues its own reasoning from the teacher's hint and writes the action.
- **If anything goes wrong** (teacher error, timeout, invalid regeneration), the original turn is delivered.

See [../docs/DESIGN.md](../docs/DESIGN.md) for how a reviewed turn works.

## Run

```bash
pip install aiohttp                       # Python 3.12
cat > proxy.json <<'JSON'
{
  "listeners": [{"listen": "127.0.0.1:18400", "upstream": "http://127.0.0.1:8000"}],
  "log_dir": "runs/demo/proxy-logs",
  "mode": "on",
  "review_every": 10,
  "record_samples": true,
  "teacher": {"url": "https://your-teacher-endpoint", "model": "your-teacher-model",
              "api": "anthropic", "key_file": "secrets/teacher.key", "view": "full"}
}
JSON
python -m teacher_proxy --config proxy.json
```

Point the agent at `http://127.0.0.1:18400`.

| Setting | Values |
|---|---|
| `mode` | `off` (pass-through), `dry` (review and log, always deliver the original), `on` |
| `teacher.api` | `anthropic` or `openai` |
| `teacher.view` | `compact` (recent turns) or `full` (the whole run) |
| `teacher.key_file` | a file with the teacher's key (or set `TEACHER_API_KEY`) |
| `auth` | optional per-trial tokens: `{"secret_file": ..., "upstream_key_file": ...}` |

All options are in [`teacher_proxy/config.py`](teacher_proxy/config.py).

## The teacher prompt

[`prompts/teacher-system.md`](prompts/teacher-system.md) is a generic template for coding agents: what the teacher sees, when to intervene, four help levels, the student's voice, and the JSON verdict. Adapt its "progress" and "signals" parts to your tasks, and set `teacher.prompt_file` to your version. The proxy only depends on the JSON verdict format. [../docs/REUSE.md](../docs/REUSE.md) says what to change.

## Isolation

[`deploy/proxy_address.sh`](deploy/proxy_address.sh) gives the proxy its own host-local address and firewall rules. Sandboxed task containers can then reach the proxy and nothing else on the host.

## Tests

```bash
cd proxy && python -m unittest discover -s tests -t .
```

No model or GPU is needed. The tests use stub servers.
