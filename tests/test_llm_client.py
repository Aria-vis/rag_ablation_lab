import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import requests

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src import llm_client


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
