from __future__ import annotations

import json
import urllib.error
from pathlib import Path
from typing import Any

import pytest

from recbole3.model.openai import OpenAICompatibleClient, dispatch_requests


class _FakeResponse:
    def __init__(self, content: str) -> None:
        self.content = content

    def __enter__(self) -> _FakeResponse:
        return self

    def __exit__(self, *args: Any) -> None:
        return None

    def read(self) -> bytes:
        return json.dumps({"choices": [{"message": {"content": self.content}}]}).encode("utf-8")


def _make_client(tmp_path: Path, **overrides: Any) -> OpenAICompatibleClient:
    kwargs: dict[str, Any] = dict(
        endpoint="http://localhost/v1/chat/completions",
        model="test-model",
        api_key_env="TEST_RECBOLE_API_KEY",
        temperature=0.0,
        max_output_tokens=10,
        request_retries=1,
        retry_backoff_sec=0.0,
        request_timeout_sec=3.0,
        cache_path=tmp_path / "responses.jsonl",
        refresh_cache=False,
    )
    kwargs.update(overrides)
    return OpenAICompatibleClient(**kwargs)


def test_openai_client_caches_across_instances_sends_auth_and_supports_refresh(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_requests: list[tuple[dict[str, Any], dict[str, str]]] = []
    call_idx = 0

    def fake_urlopen(request, *, timeout: float):
        nonlocal call_idx
        assert timeout == 3.0
        call_idx += 1
        captured_requests.append((json.loads(request.data.decode("utf-8")), dict(request.header_items())))
        return _FakeResponse(f"RESP_{call_idx}")

    monkeypatch.setenv("TEST_RECBOLE_API_KEY", "secret-token")
    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)

    client1 = _make_client(tmp_path)
    first = client1.request("rank these", system_prompt="letters only", extra_body={"stop": "\n"})
    second = client1.request("rank these", system_prompt="letters only", extra_body={"stop": "\n"})
    assert first == second == "RESP_1"
    assert len(captured_requests) == 1
    payload, headers = captured_requests[0]
    assert payload["messages"][0] == {"role": "system", "content": "letters only"}
    assert payload["stop"] == "\n"
    assert headers.get("Authorization") == "Bearer secret-token"

    # A brand new client instance pointing at the same cache file must reuse the persisted cache.
    client2 = _make_client(tmp_path)
    assert client2.request("rank these", system_prompt="letters only", extra_body={"stop": "\n"}) == "RESP_1"
    assert len(captured_requests) == 1

    # refresh_cache=True bypasses cached response and hits the endpoint again.
    client3 = _make_client(tmp_path, refresh_cache=True)
    assert client3.request("rank these", system_prompt="letters only", extra_body={"stop": "\n"}) == "RESP_2"
    assert len(captured_requests) == 2


def test_openai_client_retries_with_backoff_and_raises_on_exhaustion(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    sleeps: list[float] = []
    attempts = 0

    def flaky_urlopen(request, *, timeout: float):
        nonlocal attempts
        del request, timeout
        attempts += 1
        if attempts < 3:
            raise urllib.error.URLError("temporary failure")
        return _FakeResponse("OK_AFTER_RETRY")

    monkeypatch.setattr("time.sleep", lambda sec: sleeps.append(float(sec)))
    monkeypatch.setattr("urllib.request.urlopen", flaky_urlopen)

    client = _make_client(tmp_path, request_retries=3, retry_backoff_sec=0.5)
    assert client.request("ping") == "OK_AFTER_RETRY"
    assert attempts == 3
    assert sleeps == [0.5, 1.0]

    def always_fail(request, *, timeout: float):
        del request, timeout
        raise TimeoutError("timed out")

    monkeypatch.setattr("urllib.request.urlopen", always_fail)
    failing_client = _make_client(tmp_path, cache_path=tmp_path / "fail.jsonl", request_retries=2, retry_backoff_sec=0.1)
    with pytest.raises(RuntimeError, match="Failed to call"):
        failing_client.request("ping")


@pytest.mark.parametrize("max_concurrency", [1, 3])
def test_dispatch_requests_deduplicates_and_restores_order(max_concurrency: int) -> None:
    requested: list[str] = []

    def request(value: str) -> str:
        requested.append(value)
        return value.upper()

    assert dispatch_requests([], request, max_concurrency=max_concurrency) == []
    results = dispatch_requests(["a", "b", "a", "c", "b"], request, max_concurrency=max_concurrency)

    assert sorted(requested) == ["a", "b", "c"]
    assert len(requested) == 3
    assert results == ["A", "B", "A", "C", "B"]
