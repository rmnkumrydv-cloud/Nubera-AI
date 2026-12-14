"""Integration tests for Gate G6 FastAPI endpoints, error shapes, and up-front cost caps."""

from __future__ import annotations

from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from planner.api.main import create_app
from planner.prep.build_index import run_prep
from planner.retrieve import RetrievalIndex, load_retrieval_index
from planner.settings import Settings
from tests.fakes.fake_llm import FakeLLMState, create_fake_llm_app

INDEX_DIR = Path("data/index")
RAW_DIR = Path("data/raw")
STATUS_PATH = Path("data/status.yaml")


@pytest.fixture(scope="module")
def retrieval_index() -> RetrievalIndex:
    if not (INDEX_DIR / "chunks.jsonl").exists():
        run_prep(raw_dir=RAW_DIR, index_dir=INDEX_DIR, status_path=STATUS_PATH)
    return load_retrieval_index(index_dir=INDEX_DIR, status_path=STATUS_PATH)


def _write_models_yaml(path: Path, model_name: str, timeout_s: float = 5.0) -> None:
    path.write_text(
        f"""
models:
  - id: fake-main
    api: openai
    base_url: http://fake-llm/v1
    api_key_env: FAKE_API_KEY
    model: "{model_name}"
    price_per_million_tokens: {{input: 0.2, output: 0.5}}
    limits: {{requests_per_minute: 300, tokens_per_minute: 500000}}
    timeout_s: {timeout_s}
""",
        encoding="utf-8",
    )


def test_api_plan_success_and_all_endpoints(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retrieval_index: RetrievalIndex,
) -> None:
    monkeypatch.setenv("FAKE_API_KEY", "secret-should-not-leak")
    models_cfg = tmp_path / "models.yaml"
    _write_models_yaml(models_cfg, "ok-model")
    selected_cfg = tmp_path / "selected.yaml"

    fake_state = FakeLLMState()
    fake_app = create_fake_llm_app(fake_state)
    async_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_app))

    settings = Settings(
        models_config=models_cfg,
        selected_config=selected_cfg,
        state_dir=tmp_path / "state",
        total_budget_usd=5.0,
        max_cost_per_request_usd=0.05,
        request_timeout_s=30.0,
    )
    app = create_app(settings=settings, http_client=async_client, index_override=retrieval_index)

    with TestClient(app) as client:
        assert client.get("/healthz").json() == {"ok": True}
        r_ready = client.get("/readyz")
        assert r_ready.status_code == 200
        assert r_ready.json()["ok"] is True

        r_cfg = client.get("/v1/config")
        assert r_cfg.status_code == 200
        assert "secret-should-not-leak" not in r_cfg.text

        r_home = client.get("/")
        assert r_home.status_code == 200
        assert "SEBI &amp; NSE Compliance Planner" in r_home.text

        r_corpus = client.get("/v1/corpus")
        assert r_corpus.status_code == 200
        assert len(r_corpus.json()["documents"]) == 16

        r_search = client.get("/v1/search", params={"q": "OAuth static IP", "family": "algo"})
        assert r_search.status_code == 200
        assert len(r_search.json()["chunks"]) >= 1

        # 200 POST /v1/plan matching exact brief JSON contract
        resp = client.post(
            "/v1/plan",
            headers={"X-Request-ID": "req-g6-1"},
            json={
                "scenario": (
                    "A stockbroker wants to let retail clients run their own Python strategies "
                    "through its trading API."
                ),
                "max_cost_usd": 0.05,
            },
        )
        assert resp.status_code == 200, resp.text
        assert resp.headers["X-Request-ID"] == "req-g6-1"
        body = resp.json()
        assert set(body.keys()) == {"plan", "not_allowed", "open_questions", "usage"}
        assert len(body["plan"]) >= 1
        assert set(body["plan"][0].keys()) == {"step", "why", "citations"}
        assert set(body["plan"][0]["citations"][0].keys()) == {"document", "page", "quote"}
        assert set(body["usage"].keys()) == {
            "cost_usd",
            "input_tokens",
            "output_tokens",
            "latency_ms",
            "models",
        }

        # /v1/usage reflects spend
        r_usage = client.get("/v1/usage")
        assert r_usage.status_code == 200
        assert r_usage.json()["spent_usd"] == pytest.approx(body["usage"]["cost_usd"], abs=1e-6)

        # Up-front budget check: max_cost_usd=0.0001 -> 402 budget_exceeded + ZERO provider calls
        calls_before = sum(fake_state.call_counts.values())
        r_budget = client.post(
            "/v1/plan",
            json={
                "scenario": "A broker wants to offer retail algo API trading to clients.",
                "max_cost_usd": 0.0001,
            },
        )
        assert r_budget.status_code == 402
        assert r_budget.json()["error"]["type"] == "budget_exceeded"
        assert sum(fake_state.call_counts.values()) == calls_before

        # 422 validation error matches {error: {type, message}}
        r_val = client.post("/v1/plan", json={"scenario": "too short"})
        assert r_val.status_code == 422
        assert r_val.json()["error"]["type"] == "invalid_request"

        # 404 unknown route matches {error: {type, message}}
        r_404 = client.get("/v1/does-not-exist")
        assert r_404.status_code == 404
        assert r_404.json()["error"]["type"] == "not_found"


def test_api_upstream_502_504_and_429_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    retrieval_index: RetrievalIndex,
) -> None:
    monkeypatch.setenv("FAKE_API_KEY", "k")
    scenario_payload = {
        "scenario": (
            "A research analyst wants to offer black-box algo strategies through multiple brokers."
        )
    }

    for mode, timeout_s, expected_status, expected_type in [
        ("500", 5.0, 502, "upstream_error"),
        ("slow:0.5", 0.05, 504, "upstream_timeout"),
        ("429:2", 5.0, 429, "rate_limited"),
    ]:
        models_cfg = tmp_path / f"models_{expected_status}.yaml"
        _write_models_yaml(models_cfg, mode, timeout_s=timeout_s)
        fake_state = FakeLLMState()
        fake_state.set_rule(mode, mode=mode)
        fake_app = create_fake_llm_app(fake_state)
        async_client = httpx.AsyncClient(transport=httpx.ASGITransport(app=fake_app))

        settings = Settings(
            models_config=models_cfg,
            selected_config=tmp_path / "missing_sel.yaml",
            state_dir=tmp_path / f"state_{expected_status}",
            cache_enabled=False,
            llm_max_attempts_per_model=1,
            request_timeout_s=5.0,
        )
        app = create_app(
            settings=settings, http_client=async_client, index_override=retrieval_index
        )
        with TestClient(app) as client:
            resp = client.post("/v1/plan", json=scenario_payload)
            assert resp.status_code == expected_status, resp.text
            err = resp.json()["error"]
            assert err["type"] == expected_type
            assert err["message"]
            if expected_status == 429:
                assert "Retry-After" in resp.headers
