import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

from scripts.score_runs import estimate_query_seconds, score_raw_run
from src import llm_client
from src.runner import run_retriever_on_queries


def make_fake_response(
    status_code: int,
    body: dict | str,
    headers: dict | None = None,
) -> SimpleNamespace:
    text = body if isinstance(body, str) else json.dumps(body)
    return SimpleNamespace(
        status_code=status_code,
        text=text,
        headers=headers or {},
        ok=200 <= status_code < 300,
        json=lambda: json.loads(text),
    )


def test_is_daily_quota_error_distinguishes_daily_vs_per_minute() -> None:
    daily_resp = make_fake_response(
        429,
        "Quota exceeded for metric: generate_content_free_tier_requests, "
        "limit: 500, description: Generate content requests per day limit exceeded",
    )
    rpm_resp = make_fake_response(
        429,
        "Quota exceeded for metric: generate_content_free_tier_requests, "
        "limit: 15, description: Generate content requests per minute limit exceeded",
    )
    ok_resp = make_fake_response(200, {"choices": []})

    assert llm_client.is_daily_quota_error(daily_resp) is True
    assert llm_client.is_daily_quota_error(rpm_resp) is False
    assert llm_client.is_daily_quota_error(ok_resp) is False


def test_call_openai_endpoint_retries_per_minute_429_and_ssl_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    responses: list[object] = [
        requests.exceptions.SSLError("EOF occurred in violation of protocol"),
        make_fake_response(
            429,
            "Quota exceeded for metric: generate_content_free_tier_requests, "
            "description: requests per minute limit exceeded",
        ),
        make_fake_response(
            200,
            {
                "choices": [{"message": {"content": "Recovered passage"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        ),
    ]
    call_count = 0

    def fake_post(*args, **kwargs) -> object:
        nonlocal call_count
        item = responses[call_count]
        call_count += 1
        if isinstance(item, Exception):
            raise item
        return item

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(llm_client, "LAST_REQUEST_TIMES", {})

    text, elapsed, prompt_tokens, completion_tokens = llm_client.call_openai_endpoint(
        base_url="https://example.invalid/openai",
        model_name="gemini-3.5-flash-lite",
        prompt="hello",
        seed=42,
        timeout_seconds=10.0,
        max_retries=3,
    )

    assert call_count == 3
    assert text == "Recovered passage"
    assert elapsed >= 0.0
    assert prompt_tokens == 10
    assert completion_tokens == 5


def test_call_openai_endpoint_stops_immediately_on_daily_quota(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    call_count = 0

    def fake_post(*args, **kwargs) -> SimpleNamespace:
        nonlocal call_count
        call_count += 1
        return make_fake_response(
            429,
            "Quota exceeded for metric: generate_content_free_tier_requests, "
            "limit: 500, description: requests per day limit exceeded",
        )

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    monkeypatch.setattr(llm_client.time, "sleep", lambda seconds: None)
    monkeypatch.setattr(llm_client, "LAST_REQUEST_TIMES", {})

    with pytest.raises(RuntimeError, match="Daily LLM quota exhausted"):
        llm_client.call_openai_endpoint(
            base_url="https://example.invalid/openai",
            model_name="gemini-3.5-flash-lite",
            prompt="hello",
            seed=42,
            timeout_seconds=10.0,
            max_retries=3,
        )

    assert call_count == 1


def test_generate_text_cache_hit_preserves_original_seconds_and_skips_http(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    http_calls = 0

    def fake_post(*args, **kwargs) -> SimpleNamespace:
        nonlocal http_calls
        http_calls += 1
        return make_fake_response(
            200,
            {
                "choices": [{"message": {"content": "Cached answer"}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 4},
            },
        )

    monkeypatch.setattr(llm_client.requests, "post", fake_post)
    monkeypatch.setattr(llm_client, "LAST_REQUEST_TIMES", {})
    cfg = {
        "llm_model_name": "gemini-3.5-flash-lite",
        "llm_base_url": "https://example.invalid/openai",
        "cache_dir": str(tmp_path),
        "random_seed": 42,
    }

    llm_client.reset_call_stats()
    assert llm_client.generate_text("unique prompt", cfg) == "Cached answer"
    first_stats = llm_client.get_call_stats()
    assert http_calls == 1 and first_stats["llm_calls"] == 1

    llm_client.reset_call_stats()
    assert llm_client.generate_text("unique prompt", cfg) == "Cached answer"
    second_stats = llm_client.get_call_stats()
    assert http_calls == 1
    assert second_stats["llm_calls"] == 1
    assert second_stats["original_llm_seconds"] == pytest.approx(
        first_stats["original_llm_seconds"]
    )
    assert second_stats["prompt_tokens"] == 11 and second_stats["completion_tokens"] == 4


def test_runner_and_score_raw_run_reconstruct_uncached_latency(tmp_path: Path) -> None:
    stats_queue = iter(
        [
            {
                "llm_calls": 1,
                "actual_llm_seconds": 0.002,
                "original_llm_seconds": 2.0,
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "llm_fallbacks": 0,
            },
            {
                "llm_calls": 1,
                "actual_llm_seconds": 0.002,
                "original_llm_seconds": 2.0,
                "prompt_tokens": 10,
                "completion_tokens": 5,
                "llm_fallbacks": 0,
            },
        ]
    )
    query_runs = run_retriever_on_queries(
        lambda q, k: [("d1", 1.0)],
        {"q1": "first query"},
        top_k=1,
        reset_stats_fn=lambda: None,
        read_stats_fn=lambda: next(stats_queue),
        progress_label="test",
    )
    entry = query_runs["q1"]
    assert entry["original_llm_seconds"] == pytest.approx(2.0)
    expected = (entry["wall_ms"] / 1000.0 - 0.002) + 2.0
    assert estimate_query_seconds(entry) == pytest.approx(expected)

    raw_path = tmp_path / "toy__demo.json"
    raw_path.write_text(
        json.dumps({"retriever_name": "demo", "queries": query_runs}), encoding="utf-8"
    )
    summary, rows = score_raw_run(raw_path, {"q1": {"d1": 1}})
    assert summary["estimated_seconds_per_query"] == pytest.approx(expected)
    assert summary["avg_llm_calls"] == pytest.approx(1.0)
    assert len(rows) == 1
