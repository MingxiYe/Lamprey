"""Host-side JSONL logs: calls.jsonl (one line per proxied request) and reviews.jsonl (one line per held turn).
They live on the proxy host only; nothing here ever reaches the trial directory mounted into the sandbox.
Files are created 0600 in a 0700 directory. Writing never raises: a full disk or an odd string costs a log line,
never a delivery. Lines are ASCII JSON, so lone surrogates and U+2028 cannot split or break a record."""
from __future__ import annotations

import json
import os
import sys
import time


class Recorder:
    def __init__(self, log_dir: str, samples: bool = False) -> None:
        os.makedirs(log_dir, mode=0o700, exist_ok=True)
        self.calls = self._open(os.path.join(log_dir, "calls.jsonl"))
        self.reviews = self._open(os.path.join(log_dir, "reviews.jsonl"))
        # samples.jsonl holds whole conversations (training data): only written when the config asks for it
        self.samples = self._open(os.path.join(log_dir, "samples.jsonl")) if samples else None
        self.failures = 0

    @staticmethod
    def _open(path: str):
        fd = os.open(path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o600)
        os.fchmod(fd, 0o600)
        return os.fdopen(fd, "a", buffering=1, encoding="ascii")

    def _write(self, f, rec: dict) -> None:
        try:
            f.write(json.dumps({"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), **rec}, ensure_ascii=True, default=str) + "\n")
        except Exception as ex:
            self.failures += 1
            try:
                sys.stderr.write(f"recorder: {type(ex).__name__}: {str(ex)[:200]}\n")
            except Exception:
                pass

    def call(self, **rec) -> None:
        self._write(self.calls, rec)

    def review(self, **rec) -> None:
        self._write(self.reviews, rec)

    def sample(self, **rec) -> None:
        if self.samples is not None:
            self._write(self.samples, rec)

    def close(self) -> None:
        for f in (self.calls, self.reviews, self.samples):
            if f is None:
                continue
            try:
                f.close()
            except Exception:
                pass
