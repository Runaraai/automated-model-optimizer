"""The Hugging Face token: where it is found, and how it is kept out of argv, logs and JSON.

Resolution order: env HF_TOKEN, then ~/.config/runara-onboard/hf_token (one line, should be 0600;
ONBOARD_HF_TOKEN_FILE overrides the path for tests), then none (public repos only).

Rules:
- Never put the token on a command line (argv is visible in `ps` on both machines).
- Never write it into any JSON, log or printed line. `redact()` scrubs it from any text that might echo it.
- To a remote host it travels over ssh stdin only (see verbs/hf.py); to `local` it goes in the child's env.
"""
from __future__ import annotations

import os
from pathlib import Path

DEFAULT_FILE = Path.home() / ".config" / "runara-onboard" / "hf_token"


def token_file() -> Path:
    return Path(os.environ.get("ONBOARD_HF_TOKEN_FILE", DEFAULT_FILE)).expanduser()


def hf_token() -> tuple[str | None, str]:
    """(token or None, where it came from: 'env' | 'file' | 'none'). The source label is safe to print."""
    t = os.environ.get("HF_TOKEN", "").strip()
    if t:
        return t, "env"
    f = token_file()
    try:
        if f.is_file():
            t = f.read_text().strip().splitlines()[0].strip() if f.read_text().strip() else ""
            if t:
                return t, "file"
    except OSError:
        pass
    return None, "none"


def redact(text: str | None, token: str | None = None) -> str:
    if not text:
        return text or ""
    if token is None:
        token, _ = hf_token()
    if token and token in text:
        text = text.replace(token, "[REDACTED]")
    return text
