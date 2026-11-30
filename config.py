"""
Shared settings for the Senior Engineer agent.

Everything tunable lives here so main.py (and later the phase*.py scripts)
don't each hardcode their own model names and retry rules.

Environment overrides (no code change needed):
    GEMINI_MODEL            primary model        (default: gemini-3.1-flash-lite)
    GEMINI_FALLBACK_MODELS  comma-separated list tried when the primary is
                            overloaded           (default: gemini-3.6-flash)
"""

import os
import random
import re


def _csv(name: str, default: str) -> list[str]:
    return [m.strip() for m in os.environ.get(name, default).split(",") if m.strip()]


# --- Models ------------------------------------------------------------------
PRIMARY_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
FALLBACK_MODELS = _csv("GEMINI_FALLBACK_MODELS", "gemini-3.6-flash")
# Ordered, de-duplicated: primary first, then fallbacks.
MODEL_CHAIN: tuple[str, ...] = tuple(dict.fromkeys([PRIMARY_MODEL, *FALLBACK_MODELS]))

# --- Reliability -------------------------------------------------------------
# Short retries per model, then fail over to the next model. Worst case with
# two models is ~6 attempts and roughly 12s of waiting, instead of long
# stacked retry loops (LangChain's own retries + ours).
RETRY_DELAYS = (1.5, 4.0)
# After a model exhausts its retries, skip it for this many seconds so the
# following tool-loop steps / requests don't waste time hitting it again.
MODEL_COOLDOWN = 45
# Hard cap per single API call, in seconds.
REQUEST_TIMEOUT = 60
# Max graph steps per request (agent <-> tools round trips). Stops runaway loops.
RECURSION_LIMIT = 12

# --- Speed -------------------------------------------------------------------
# Below this many characters of code, the whole snippet fits comfortably in
# the prompt: skip embeddings/reranker/tool calls and answer with ONE model
# call. Above it, the RAG `search_codebase` tool is used.
SMALL_CODE_CHARS = 12_000

DB_PATH = "agent_memory.db"

# --- Transient error detection ----------------------------------------------
_TRANSIENT_CODES = {429, 500, 502, 503, 504}
_TRANSIENT_RE = re.compile(
    r"\b(429|500|502|503|504)\b"
    r"|UNAVAILABLE|RESOURCE_EXHAUSTED|INTERNAL|DEADLINE_EXCEEDED"
    r"|overloaded|high demand|timed out|Timeout|ReadError|ConnectError"
)


def is_transient(error: BaseException) -> bool:
    """True for errors worth retrying / failing over (overload, quota burst,
    timeouts). Checks structured status codes first, then falls back to the
    message text. Word-boundary matching avoids false hits like 'line 5003'."""
    for attr in ("code", "status_code"):
        value = getattr(error, attr, None)
        if isinstance(value, int) and value in _TRANSIENT_CODES:
            return True
    return bool(_TRANSIENT_RE.search(str(error)))


def backoff_delay(base: float) -> float:
    """Base delay with +/-25% jitter so parallel users don't retry in lockstep."""
    return base * (0.75 + random.random() * 0.5)