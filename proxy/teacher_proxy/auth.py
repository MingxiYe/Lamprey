"""Trial tokens and secret masking.

Trial tokens (config section `auth`): the sandbox never holds the model server's key. bench gives each trial
trial_token(secret, trial_name) as its session id (Claude Code sends it as x-api-key and as a Bearer token).
The proxy checks it against the trial name in the URL and replaces it with the real upstream key on the way
out. Without the secret, which stays on the proxy host, one trial cannot act for another.

Masking: every text that goes to the teacher or into the logs passes through a Masker, which replaces the known
secrets (upstream key, teacher key, the request's own key or token) and generic credential patterns."""
from __future__ import annotations

import hashlib
import hmac
import re

GENERIC = re.compile(r"\b(?:sk-[A-Za-z0-9_\-]{20,}|hf_[A-Za-z0-9]{30,}|gh[pousr]_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16})\b"
                     r"|Bearer\s+[A-Za-z0-9._~+/\-]{20,}=*")
MASK = "<redacted>"


def trial_token(secret: bytes, trial: str) -> str:
    return hmac.new(secret, trial.encode(), hashlib.sha256).hexdigest()[:40]


def request_token(headers) -> str | None:
    """The key or token an agent request carries (Bearer first, as vLLM checks Bearer). harbor 0.26 passes Claude Code
    only ANTHROPIC_API_KEY (it empties ANTHROPIC_AUTH_TOKEN), so v4 agents send x-api-key alone; an empty Bearer
    falls back to it too."""
    auth = headers.get("Authorization", "")
    if auth[:7].lower() == "bearer ":
        return auth[7:].strip() or headers.get("x-api-key") or None
    return headers.get("x-api-key") or None


class Masker:
    def __init__(self, *secrets: str | None) -> None:
        self.secrets = sorted({s for s in secrets if s and len(s) >= 6}, key=len, reverse=True)

    def __call__(self, text):
        if not isinstance(text, str) or not text:
            return text
        for s in self.secrets:
            text = text.replace(s, MASK)
        return GENERIC.sub(MASK, text)

    def deep(self, obj):
        """Mask every string inside a JSON-like object (keys included)."""
        if isinstance(obj, str):
            return self(obj)
        if isinstance(obj, dict):
            return {self(k): self.deep(v) for k, v in obj.items()}
        if isinstance(obj, (list, tuple)):
            return [self.deep(v) for v in obj]
        return obj
