"""Reliable chat API client supporting offline mock_llm.py and live OpenAI-compatible endpoints."""
import os
import time
import warnings
import requests
import mock_llm


BASE_DELAY = 0.05
MAX_RETRIES = 3
DEFAULT_MODEL = "openai/gpt-4o-mini"

STATS = {
    "post_calls": 0,
    "rate_limit_retries": 0,
    "length_truncations": 0,
}


def reset_stats() -> None:
    """Reset client request and retry counters."""
    STATS["post_calls"] = 0
    STATS["rate_limit_retries"] = 0
    STATS["length_truncations"] = 0


def call_llm(
    messages: list[dict[str, str]],
    temperature: float = 0.0,
    max_tokens: int = 300,
    url: str | None = None,
    api_key: str | None = None,
) -> str:
    """Send a chat completion request with exponential-backoff retry on HTTP 429.

    Uses mock_llm.post by default. When LLM_MODE=live is set in the environment,
    routes to requests.post using LLM_API_URL and LLM_API_KEY without hardcoding keys.
    """
    mode = os.getenv("LLM_MODE", "mock").strip().lower()

    if mode == "live":
        target_url = url or os.getenv("LLM_API_URL", "https://api.openai.com/v1/chat/completions")
        token = api_key if api_key is not None else os.getenv("LLM_API_KEY", "")
        post_fn = requests.post
    else:
        target_url = url or mock_llm.URL
        token = api_key if api_key is not None else os.getenv("LLM_API_KEY", "mock-secret-key")
        post_fn = mock_llm.post

    headers = {"Content-Type": "application/json"}
    if token:
        headers["Authorization"] = f"Bearer {token}"

    payload = {
        "model": DEFAULT_MODEL,
        "messages": messages,
        "temperature": temperature,
        "max_tokens": max_tokens,
    }

    for attempt in range(MAX_RETRIES + 1):
        STATS["post_calls"] += 1
        response = post_fn(target_url, headers=headers, json=payload)
        status = response.status_code

        if status == 200:
            body = response.json()
            choice = body["choices"][0]
            if choice.get("finish_reason") == "length":
                STATS["length_truncations"] += 1
                warnings.warn("LLM response truncated (finish_reason='length').", RuntimeWarning)
            return choice["message"]["content"]

        if status == 429:
            if attempt < MAX_RETRIES:
                STATS["rate_limit_retries"] += 1
                time.sleep(BASE_DELAY * (2 ** attempt))
                continue
            raise RuntimeError(f"HTTP 429: Rate limit exceeded after {MAX_RETRIES} retries.")

        if status in (400, 401, 404):
            raise RuntimeError(f"HTTP {status}: Non-retryable API error.")

        raise RuntimeError(f"HTTP {status}: Unexpected API failure.")

    raise RuntimeError("Unreachable retry state.")
