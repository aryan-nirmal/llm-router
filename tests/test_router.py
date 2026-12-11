from __future__ import annotations

import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import httpx
import pytest
from fastapi.testclient import TestClient

from main import create_app
from provider import FakeProvider, ProviderError, SarvamProvider
from router import (
    DEEPSEEK_MODEL,
    DEFAULT_MODEL,
    GLM_MODEL,
    calculate_cost_inr,
    route_prompt,
)
from storage import MemoryCache, RedisCache, create_cache


def test_routing_easy_and_hard_prompts() -> None:
    easy = route_prompt("What is the capital of India?")
    assert easy.model == DEFAULT_MODEL
    assert "Easy prompt" in easy.reason

    hard_code = route_prompt("Debug a race condition in this async Python worker.")
    assert hard_code.model == DEEPSEEK_MODEL
    assert "Hard prompt" in hard_code.reason

    hard_analysis = route_prompt(
        "Compare the architecture tradeoff between event sourcing and CRUD."
    )
    assert hard_analysis.model == GLM_MODEL
    assert "Hard prompt" in hard_analysis.reason


def test_cost_calculation_exact_inr_rates() -> None:
    assert calculate_cost_inr("sarvam-105b", 1_000_000, 1_000_000) == pytest.approx(35.0)
    assert calculate_cost_inr("deepseekv4.1-flash-1017", 1_000_000, 1_000_000) == pytest.approx(69.0)
    assert calculate_cost_inr("glm5.3-flash", 1_000_000, 1_000_000) == pytest.approx(58.5)

    # Fractional token counts
    assert calculate_cost_inr("sarvam-105b", 500, 200) == pytest.approx(
        (500 * 10.0 + 200 * 25.0) / 1_000_000
    )


def test_cache_hit_skips_provider_and_logs_zero_cost(tmp_path: Path) -> None:
    db_path = tmp_path / "test.db"
    provider = FakeProvider()
    app = create_app(provider=provider, cache=MemoryCache(), db_path=db_path)
    client = TestClient(app)

    first = client.post("/v1/chat", json={"prompt": "What is the capital of India?"})
    assert first.status_code == 200
    first_data = first.json()
    assert first_data["cache_hit"] is False
    assert first_data["model"] == "sarvam-105b"
    assert first_data["cost_inr"] > 0
    assert len(provider.calls) == 1

    second = client.post("/v1/chat", json={"prompt": "What is the capital of India?"})
    assert second.status_code == 200
    second_data = second.json()
    assert second_data["cache_hit"] is True
    assert second_data["response"] == first_data["response"]
    assert second_data["cost_inr"] == 0.0
    assert second_data["input_tokens"] == 0
    assert second_data["output_tokens"] == 0
    assert len(provider.calls) == 1

    stats = client.get("/stats").json()
    assert stats["request_count"] == 2
    assert stats["cache_hit_rate"] == pytest.approx(0.5)


def test_semantic_cache_hits_near_identical_and_misses_unrelated(tmp_path: Path) -> None:
    provider = FakeProvider()
    app = create_app(provider=provider, cache=MemoryCache(), db_path=tmp_path / "semantic.db")
    client = TestClient(app)

    first = client.post("/v1/chat", json={"prompt": "What is the capital of India?"})
    near = client.post("/v1/chat", json={"prompt": "Tell me the capital of India?"})
    unrelated = client.post("/v1/chat", json={"prompt": "Explain photosynthesis in one sentence."})

    assert first.status_code == 200
    assert near.status_code == 200
    assert unrelated.status_code == 200

    assert first.json()["cache_hit"] is False
    assert near.json()["cache_hit"] is True
    assert near.json()["cost_inr"] == 0.0
    assert "semantic cache hit" in near.json()["routing_reason"]
    assert unrelated.json()["cache_hit"] is False
    assert len(provider.calls) == 2


def test_create_cache_selects_redis_when_redis_url_set(monkeypatch: pytest.MonkeyPatch) -> None:
    class DummyRedisClient:
        pass

    import redis

    monkeypatch.setattr(redis, "from_url", lambda url, decode_responses=True: DummyRedisClient())
    cache = create_cache("redis://localhost:6379/0")
    assert isinstance(cache, RedisCache)
    assert isinstance(create_cache(""), MemoryCache)


def test_fallback_on_timeout_and_error(tmp_path: Path) -> None:
    db_path = tmp_path / "fallback.db"
    provider = FakeProvider(timeout_models={"sarvam-105b"})
    app = create_app(provider=provider, cache=MemoryCache(), db_path=db_path)
    client = TestClient(app)

    resp = client.post("/v1/chat", json={"prompt": "Name three oceans."})
    assert resp.status_code == 200
    data = resp.json()
    assert data["fallback_used"] is True
    assert data["model"] == "glm5.3-flash"
    assert "fallback from sarvam-105b to glm5.3-flash" in data["routing_reason"]
    assert [m for m, _ in provider.calls] == ["sarvam-105b", "glm5.3-flash"]

    with sqlite3.connect(db_path) as conn:
        row = conn.execute(
            "SELECT model, fallback_used FROM request_logs ORDER BY id DESC LIMIT 1"
        ).fetchone()
    assert row == ("glm5.3-flash", 1)


def test_all_models_failing_returns_502(tmp_path: Path) -> None:
    provider = FakeProvider(
        fail_models={"sarvam-105b", "glm5.3-flash", "deepseekv4.1-flash-1017"}
    )
    app = create_app(provider=provider, cache=MemoryCache(), db_path=tmp_path / "fail.db")
    client = TestClient(app)

    resp = client.post("/v1/chat", json={"prompt": "Hello"})
    assert resp.status_code == 502


def test_stats_and_dashboard_endpoints(tmp_path: Path) -> None:
    app = create_app(
        provider=FakeProvider(),
        cache=MemoryCache(),
        db_path=tmp_path / "stats.db",
    )
    client = TestClient(app)

    client.post("/v1/chat", json={"prompt": "Say hi."})
    client.post("/v1/chat", json={"prompt": "Debug a SQL deadlock."})

    stats = client.get("/stats")
    assert stats.status_code == 200
    body = stats.json()
    assert body["request_count"] == 2
    assert body["p95_latency_ms"] >= 0
    assert body["total_cost_inr"] > 0
    assert body["cache_hit_rate"] == 0.0
    assert set(body["per_model_share"].keys()) == {"sarvam-105b", "deepseekv4.1-flash-1017"}

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "text/html" in dash.headers["content-type"]
    assert "LLM Router Dashboard" in dash.text
    assert "sarvam-105b" in dash.text
    assert "deepseekv4.1-flash-1017" in dash.text


@pytest.mark.anyio
async def test_sarvam_provider_requires_api_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("SARVAM_API_KEY", raising=False)
    provider = SarvamProvider()
    with pytest.raises(ProviderError, match="SARVAM_API_KEY"):
        await provider.chat("sarvam-105b", "hello")


@pytest.mark.anyio
async def test_sarvam_provider_posts_openai_compatible_payload(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured: dict = {}

    def handler(request: httpx.Request) -> httpx.Response:
        captured["url"] = str(request.url)
        captured["auth"] = request.headers.get("Authorization")
        captured["body"] = request.read().decode("utf-8")
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "Namaste"}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 5},
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    class PatchedAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", PatchedAsyncClient)

    provider = SarvamProvider(api_key="test-secret-key")
    res = await provider.chat("sarvam-105b", "Say namaste")

    assert captured["url"] == "https://api.sarvam.ai/v2/chat/completions"
    assert captured["auth"] == "Bearer test-secret-key"
    assert res.content == "Namaste"
    assert res.input_tokens == 10
    assert res.output_tokens == 5


@pytest.mark.anyio
async def test_sarvam_provider_rejects_null_content(monkeypatch: pytest.MonkeyPatch) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": None}}],
                "usage": {"prompt_tokens": 10, "completion_tokens": 50},
            },
        )

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    class PatchedAsyncClient(real_async_client):
        def __init__(self, *args, **kwargs):
            kwargs["transport"] = transport
            super().__init__(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", PatchedAsyncClient)

    provider = SarvamProvider(api_key="test-secret-key")
    with pytest.raises(ProviderError, match="empty or null content"):
        await provider.chat("sarvam-105b", "Say hi")
