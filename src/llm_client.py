import os
import time
from pathlib import Path

import requests
from dotenv import load_dotenv

from src.cache import get_cached_response, make_cache_key, save_cached_response

RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}
SEED_UNSUPPORTED_URLS: set[str] = set()
ENV_LOADED = False
LAST_REQUEST_TIMES: dict[str, float] = {}
CONSECUTIVE_FAILURES = 0

CALL_STATS: dict[str, float | int] = {
    "llm_calls": 0,
    "actual_llm_seconds": 0.0,
    "original_llm_seconds": 0.0,
    "prompt_tokens": 0,
    "completion_tokens": 0,
    "llm_fallbacks": 0,
}


def ensure_env_loaded() -> None:
    global ENV_LOADED
    if not ENV_LOADED:
        load_dotenv()
        ENV_LOADED = True


def reset_call_stats() -> None:
    """Reset module-level LLM call counters before running a query."""
    CALL_STATS["llm_calls"] = 0
    CALL_STATS["actual_llm_seconds"] = 0.0
    CALL_STATS["original_llm_seconds"] = 0.0
    CALL_STATS["prompt_tokens"] = 0
    CALL_STATS["completion_tokens"] = 0
    CALL_STATS["llm_fallbacks"] = 0


def get_call_stats() -> dict[str, float | int]:
    """Return a snapshot of accumulated LLM call statistics."""
    return dict(CALL_STATS)


def record_llm_fallback() -> None:
    """Increment the fallback counter when a generation cannot be parsed."""
    CALL_STATS["llm_fallbacks"] = int(CALL_STATS["llm_fallbacks"]) + 1


def is_ollama_native_url(base_url: str) -> bool:
    cleaned = base_url.rstrip("/").lower()
    if cleaned.endswith("/v1") or "/openai" in cleaned:
        return False
    return "11434" in cleaned or cleaned.endswith("/api")


def is_daily_quota_error(response: requests.Response) -> bool:
    """Return True only when a 429 response specifically indicates a daily quota cap."""
    if response.status_code != 429:
        return False
    lowered = response.text.lower()
    if "per minute" in lowered or "per_minute" in lowered or "requestsperminute" in lowered:
        return False
    return (
        "per day" in lowered
        or "per_day" in lowered
        or "requestsperday" in lowered
        or "rpd" in lowered
    )


def parse_retry_wait(response: requests.Response, attempt: int) -> float:
    retry_after = response.headers.get("Retry-After")
    if retry_after is not None:
        try:
            return min(float(retry_after), 30.0)
        except ValueError:
            pass
    return min(2.0 * (2**attempt), 20.0)


def wait_for_rate_limit(base_url: str, min_interval_seconds: float) -> None:
    if min_interval_seconds <= 0.0:
        return

    now = time.monotonic()
    last_time = LAST_REQUEST_TIMES.get(base_url, 0.0)
    if last_time > 0.0:
        elapsed = now - last_time
        if elapsed < min_interval_seconds:
            time.sleep(min_interval_seconds - elapsed)
    LAST_REQUEST_TIMES[base_url] = time.monotonic()


def call_ollama_endpoint(
    base_url: str, model_name: str, prompt: str, seed: int, timeout_seconds: float
) -> tuple[str, float, int, int]:
    root = base_url.rstrip("/")
    endpoint = f"{root}/generate" if root.endswith("/api") else f"{root}/api/generate"
    payload = {
        "model": model_name,
        "prompt": prompt,
        "stream": False,
        "options": {"temperature": 0, "seed": seed},
    }

    start_time = time.perf_counter()
    response = requests.post(endpoint, json=payload, timeout=timeout_seconds)
    response.raise_for_status()
    generation_seconds = time.perf_counter() - start_time

    body = response.json()
    text = str(body.get("response", "")).strip()
    prompt_tokens = int(body.get("prompt_eval_count", 0))
    completion_tokens = int(body.get("eval_count", 0))
    return text, generation_seconds, prompt_tokens, completion_tokens


def build_openai_headers() -> dict[str, str]:
    """Build JSON and optional Bearer auth headers for an OpenAI-compatible endpoint."""
    ensure_env_loaded()
    api_key = (
        os.environ.get("LLM_API_KEY", "").strip() or os.environ.get("OPENAI_API_KEY", "").strip()
    )
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    return headers


def build_openai_payload(
    model_name: str,
    prompt: str,
    seed: int,
    include_seed: bool,
    reasoning_effort: str,
) -> dict:
    """Build the JSON chat completions payload with deterministic generation settings."""
    payload: dict = {
        "model": model_name,
        "temperature": 0,
        "messages": [{"role": "user", "content": prompt}],
    }
    if include_seed:
        payload["seed"] = seed
    if reasoning_effort:
        payload["reasoning_effort"] = reasoning_effort
    return payload


def parse_openai_response(
    response: requests.Response, generation_seconds: float
) -> tuple[str, float, int, int]:
    """Validate and extract text, latency, and token usage from a chat completion."""
    body = response.json()
    choices = body.get("choices") or []
    if not choices:
        raise ValueError("Empty choices returned by LLM endpoint.")

    content = choices[0].get("message", {}).get("content", "")
    text = str(content).strip()
    usage = body.get("usage") or {}
    prompt_tokens = int(usage.get("prompt_tokens", 0))
    completion_tokens = int(usage.get("completion_tokens", 0))
    return text, generation_seconds, prompt_tokens, completion_tokens


def call_openai_endpoint(
    base_url: str,
    model_name: str,
    prompt: str,
    seed: int,
    timeout_seconds: float,
    min_interval_seconds: float = 0.0,
    reasoning_effort: str = "",
    max_retries: int = 3,
) -> tuple[str, float, int, int]:
    """Call an OpenAI-compatible chat endpoint with rate-limit pacing and transient retries."""
    headers = build_openai_headers()
    endpoint = f"{base_url.rstrip('/')}/chat/completions"
    include_seed = base_url not in SEED_UNSUPPORTED_URLS
    last_error = "Exceeded max retries calling LLM endpoint."

    for attempt in range(max_retries + 1):
        payload = build_openai_payload(model_name, prompt, seed, include_seed, reasoning_effort)
        wait_for_rate_limit(base_url, min_interval_seconds)
        req_start = time.perf_counter()
        try:
            response = requests.post(
                endpoint, headers=headers, json=payload, timeout=timeout_seconds
            )
        except requests.RequestException as exc:
            if attempt < max_retries:
                last_error = str(exc)
                time.sleep(min(2.0 * (2**attempt), 20.0))
                continue
            raise
        generation_seconds = time.perf_counter() - req_start

        if response.status_code == 400 and include_seed and "seed" in response.text.lower():
            SEED_UNSUPPORTED_URLS.add(base_url)
            include_seed = False
            continue
        if is_daily_quota_error(response):
            raise RuntimeError(f"Daily LLM quota exhausted: {response.text[:800]}")
        if response.status_code in RETRYABLE_STATUS_CODES and attempt < max_retries:
            last_error = f"HTTP {response.status_code}: {response.text[:800]}"
            time.sleep(parse_retry_wait(response, attempt))
            continue
        if not response.ok:
            raise requests.HTTPError(
                f"HTTP {response.status_code}: {response.text[:800]}", response=response
            )
        return parse_openai_response(response, generation_seconds)

    raise requests.RequestException(last_error)


def record_call_timing_stats(
    actual_seconds: float,
    generation_seconds: float,
    prompt_tokens: int,
    completion_tokens: int,
) -> None:
    CALL_STATS["actual_llm_seconds"] = float(CALL_STATS["actual_llm_seconds"]) + actual_seconds
    CALL_STATS["original_llm_seconds"] = float(CALL_STATS["original_llm_seconds"]) + float(
        generation_seconds
    )
    CALL_STATS["prompt_tokens"] = int(CALL_STATS["prompt_tokens"]) + int(prompt_tokens)
    CALL_STATS["completion_tokens"] = int(CALL_STATS["completion_tokens"]) + int(completion_tokens)


def call_configured_endpoint(
    base_url: str,
    model_name: str,
    prompt: str,
    seed: int,
    timeout_seconds: float,
    min_interval_seconds: float,
    reasoning_effort: str,
) -> tuple[str, float, int, int]:
    if is_ollama_native_url(base_url):
        return call_ollama_endpoint(base_url, model_name, prompt, seed, timeout_seconds)
    return call_openai_endpoint(
        base_url,
        model_name,
        prompt,
        seed,
        timeout_seconds,
        min_interval_seconds=min_interval_seconds,
        reasoning_effort=reasoning_effort,
    )


def generate_text(prompt: str, config: dict, use_cache: bool = True) -> str | None:
    """Call the configured LLM endpoint with caching, temperature 0, and stat tracking."""
    global CONSECUTIVE_FAILURES

    CALL_STATS["llm_calls"] = int(CALL_STATS["llm_calls"]) + 1
    model_name = str(config["llm_model_name"])
    base_url = str(config["llm_base_url"]).rstrip("/")
    seed = int(config.get("random_seed", 42))
    reasoning_effort = str(config.get("llm_reasoning_effort") or "").strip()
    settings: dict = {"temperature": 0, "seed": seed}
    if reasoning_effort:
        settings["reasoning_effort"] = reasoning_effort

    cache_path = Path(config.get("cache_dir", "cache")) / "llm_cache.sqlite"
    cache_key = make_cache_key(model_name, prompt, settings)
    call_start = time.perf_counter()

    if use_cache:
        cached = get_cached_response(cache_path, cache_key)
        if cached is not None:
            record_call_timing_stats(
                time.perf_counter() - call_start,
                float(cached["generation_seconds"]),
                int(cached["prompt_tokens"]),
                int(cached["completion_tokens"]),
            )
            return cached["response_text"]

    try:
        text, generation_seconds, prompt_tokens, completion_tokens = call_configured_endpoint(
            base_url,
            model_name,
            prompt,
            seed,
            float(config.get("llm_timeout_seconds", 45.0)),
            float(config.get("llm_min_interval_seconds", 0.0)),
            reasoning_effort,
        )
        if not text:
            raise ValueError("LLM returned empty text.")
        CONSECUTIVE_FAILURES = 0
    except (requests.RequestException, ValueError, KeyError) as exc:
        CONSECUTIVE_FAILURES += 1
        print(f"LLM call failed ({model_name}): {exc}")
        CALL_STATS["actual_llm_seconds"] = float(CALL_STATS["actual_llm_seconds"]) + (
            time.perf_counter() - call_start
        )
        CALL_STATS["llm_fallbacks"] = int(CALL_STATS["llm_fallbacks"]) + 1
        max_failures = int(config.get("llm_max_consecutive_failures", 5))
        if CONSECUTIVE_FAILURES >= max_failures:
            raise RuntimeError(
                f"Stopping after {CONSECUTIVE_FAILURES} consecutive LLM failures: {exc}"
            ) from exc
        return None

    actual_seconds = time.perf_counter() - call_start
    if use_cache:
        save_cached_response(
            cache_path,
            cache_key,
            model_name,
            prompt,
            settings,
            text,
            generation_seconds,
            prompt_tokens,
            completion_tokens,
        )
    record_call_timing_stats(actual_seconds, generation_seconds, prompt_tokens, completion_tokens)
    return text
