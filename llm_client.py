"""Chat API client. Uses mock_llm by default.

For a real endpoint set LLM_MODE=live and LLM_API_KEY (env or .env).
Optional: LLM_URL, LLM_MODEL.
"""
import logging
import os
import time

import mock_llm

MODEL = "openai/gpt-4o-mini"
BASE_DELAY = 0.05  # retry n waits BASE_DELAY * 2**n
MAX_RETRIES = 3    # only for 429
_MISSING = object()

STATS = {"requests": 0, "rate_limited": 0, "recovered": 0, "length": 0}


class LLMError(RuntimeError):
    """API error with its HTTP status."""

    def __init__(self, status_code, message):
        """Store status code and message."""
        super().__init__(f"HTTP {status_code}: {message}")
        self.status_code = status_code


def reset_stats():
    """Reset the counters."""
    for k in STATS:
        STATS[k] = 0


def _load_dotenv(path=".env"):
    """Load KEY=VALUE lines from .env if it exists."""
    if os.path.exists(path):
        with open(path, encoding="utf-8") as f:
            for line in f:
                if "=" in line and not line.lstrip().startswith("#"):
                    k, v = line.strip().split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _transport():
    """Pick mock or live: returns (post, url, key, model)."""
    if os.environ.get("LLM_MODE", "").lower() == "live":
        import requests
        _load_dotenv()
        key = os.environ.get("LLM_API_KEY") or os.environ.get("OPENROUTER_API_KEY")
        if not key:
            raise LLMError(401, "LLM_MODE=live needs LLM_API_KEY in the environment or in .env")
        return requests.post, os.environ.get("LLM_URL", mock_llm.URL), key, os.environ.get("LLM_MODEL", MODEL)
    return mock_llm.post, mock_llm.URL, "offline-mock-key", MODEL


def call_llm_full(messages, temperature=0.0, max_tokens=300, url=None, api_key=_MISSING):
    """Send a chat request; return text, finish_reason and usage.

    Retries 429 with backoff, raises LLMError for 400/401/404.
    url and api_key are only overridden in the demos (api_key=None = no auth header).
    """
    post, default_url, key, model = _transport()
    url = url or default_url
    key = key if api_key is _MISSING else api_key
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = f"Bearer {key}"
    payload = {"model": model, "messages": messages, "temperature": temperature, "max_tokens": max_tokens}

    seen_429 = 0
    for attempt in range(MAX_RETRIES + 1):
        STATS["requests"] += 1
        resp = post(url, headers=headers, json=payload, timeout=60)
        if resp.status_code == 200:
            STATS["recovered"] += seen_429
            choice = resp.json()["choices"][0]
            finish = choice.get("finish_reason")
            if finish == "length":
                STATS["length"] += 1
                logging.getLogger("llm_client").warning("reply truncated: finish_reason='length' (max_tokens=%s)", max_tokens)
            return {"text": choice["message"]["content"], "finish_reason": finish, "truncated": finish == "length",
                    "usage": resp.json().get("usage", {}), "attempts": attempt + 1}
        if resp.status_code == 429:
            STATS["rate_limited"] += 1
            seen_429 += 1
            if attempt < MAX_RETRIES:
                time.sleep(BASE_DELAY * 2 ** attempt)
                continue
            raise LLMError(429, f"still rate limited after {MAX_RETRIES} retries")
        try:
            msg = resp.json().get("error", {}).get("message", "")
        except Exception:
            msg = getattr(resp, "text", "")
        hint = {400: "bad request (check model / messages)", 401: "missing or invalid API key",
                404: "wrong endpoint URL"}.get(resp.status_code, "unexpected status")
        raise LLMError(resp.status_code, f"{hint}: {msg}")
    raise LLMError(429, "retries exhausted")


def call_llm(messages, temperature=0.0, max_tokens=300):
    """Send a chat request and return just the text."""
    return call_llm_full(messages, temperature=temperature, max_tokens=max_tokens)["text"]


ROLE = {"system": "system", "human": "user", "ai": "assistant"}


def lc_to_dicts(messages):
    """LangChain messages -> API message dicts."""
    return [{"role": ROLE[m.type], "content": m.content} for m in messages]


def lc_llm(prompt_value):
    """Chain step: prompt value or message list -> call_llm -> text."""
    msgs = prompt_value.to_messages() if hasattr(prompt_value, "to_messages") else prompt_value
    return call_llm(lc_to_dicts(msgs))
