"""Claude Code agent for rollouts: harbor's public ClaudeCode agent with a fixed protocol environment.

This subclass changes four things:

1. Install. When CC_BINARY (glibc build) or CC_BINARY_MUSL (musl build) names a local file, that binary is uploaded
   to /usr/bin/claude inside the task container, so sandboxes need no network. Without them, harbor's own install
   runs. If CC_VERSION is set, the installed version must match it. The image gets a user `agent` where it has none.
2. Stale binaries. Some task images already carry an older Claude Code earlier on the agent's PATH. After the install,
   every other `claude` in the usual locations (/usr/local/bin, ~/.local/bin) is moved aside (to <path>.prebaked-old)
   and linked to /usr/bin/claude, inside the task container only, so every task runs the same build.
3. Disabled tools: DISALLOWED_TOOLS is the default of the `disallowed_tools` option.
4. Environment: PROTOCOL_ENV overrides the same names in the trial's agent env, so a run cannot drift from the
   protocol through live.json or the trial service's defaults. Other env passes through.

An optional turn cap is harbor's own `max_turns` option (live.json "agent_kwargs": {"max_turns": N}).

Environment variables read at import time: CC_BINARY, CC_BINARY_MUSL, CC_VERSION.
"""
import os
from pathlib import Path

from harbor.agents.installed.claude_code import ClaudeCode
from harbor.environments.base import BaseEnvironment

CC_VERSION = os.environ.get("CC_VERSION", "")
CC_BINARY = os.environ.get("CC_BINARY", "")
CC_BINARY_MUSL = os.environ.get("CC_BINARY_MUSL", "")

DISALLOWED_TOOLS = ("WebSearch,WebFetch,Workflow,Skill,CronCreate,CronDelete,CronList,ScheduleWakeup,"
                    "EnterWorktree,ExitWorktree,NotebookEdit,ReportFindings,ListAgents")
PROTOCOL_ENV = {
    "CLAUDE_CODE_MAX_CONTEXT_TOKENS": "262144",       # an unknown model id is taken as a 200,000 window otherwise
    "CLAUDE_CODE_AUTO_COMPACT_WINDOW": "262144",
    # Compaction starts at 0.7 x (262,144 - 20,000) = 169,501 tokens. The server rejects any prompt longer than the
    # context window minus the maximum output (262,144 - 65,536 = 196,608). A higher percentage leaves only a few
    # thousand tokens of margin, and one large tool result can cross the line before compaction runs.
    "CLAUDE_AUTOCOMPACT_PCT_OVERRIDE": "70",
    "CLAUDE_CODE_MAX_OUTPUT_TOKENS": "65536",
    "CLAUDE_CODE_MAX_RETRIES": "15",
    "CLAUDE_STREAM_IDLE_TIMEOUT_MS": "1800000",
    "CLAUDE_CODE_DISABLE_NONSTREAMING_FALLBACK": "1",
    "FORCE_AUTO_BACKGROUND_TASKS": "0",
}

# Runs as root inside the task container (never on the host).
_RELINK = (
    'for p in /usr/local/bin/claude /root/.local/bin/claude /home/*/.local/bin/claude; do '
    '[ -e "$p" ] || [ -L "$p" ] || continue; '
    '[ "$(readlink -f "$p")" = /usr/bin/claude ] && continue; '
    'mv -f "$p" "$p.prebaked-old" && ln -s /usr/bin/claude "$p" && echo "relinked $p"; '
    'done; true'
)


class ClaudeCodeAgent(ClaudeCode):
    @staticmethod
    def name() -> str:
        return "claude-code-rollout"

    def __init__(self, *args, **kwargs):
        if kwargs.get("disallowed_tools") is None:
            kwargs["disallowed_tools"] = DISALLOWED_TOOLS
        super().__init__(*args, **kwargs)
        self._extra_env.update(PROTOCOL_ENV)

    async def _local_binary(self, environment: BaseEnvironment) -> Path | None:
        """The local binary matching the container's CPU and C library, or None when none is configured."""
        if not CC_BINARY and not CC_BINARY_MUSL:
            return None
        arch = (await self.exec_as_root(environment, command="uname -m")).stdout.strip()
        musl = (await self.exec_as_root(
            environment, command="ls /lib/ld-musl-* /usr/lib/ld-musl-* >/dev/null 2>&1 && echo musl || echo glibc"
        )).stdout.strip() == "musl"
        path = CC_BINARY_MUSL if musl else CC_BINARY
        if arch not in ("x86_64", "amd64") or not path or not os.path.isfile(path):
            raise RuntimeError(f"no Claude Code binary for a {arch} {'musl' if musl else 'glibc'} container "
                               f"(CC_BINARY, CC_BINARY_MUSL)")
        return Path(path)

    async def install(self, environment: BaseEnvironment) -> None:
        await self.exec_as_root(environment, command=(
            "id agent >/dev/null 2>&1 || useradd -M -s /usr/sbin/nologin agent 2>/dev/null || adduser -D -H agent"))
        binary = await self._local_binary(environment)
        if binary is None:
            await super().install(environment)
        else:
            await environment.upload_file(binary, "/usr/bin/claude")
            await self.exec_as_root(environment, command="chown root:root /usr/bin/claude && chmod 0755 /usr/bin/claude")
        await self.exec_as_root(environment, command=_RELINK)
        result = await self.exec_as_root(environment, command="/usr/bin/claude --version")
        actual = self.parse_version(result.stdout or "")
        if CC_VERSION and actual != CC_VERSION:
            raise RuntimeError(f"Claude Code version mismatch: expected {CC_VERSION}, installed {actual}")
