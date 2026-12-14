"""Smoke tests for service health and CLI stubs."""

from __future__ import annotations

from fastapi.testclient import TestClient

from planner.api.main import app


def test_healthz() -> None:
    client = TestClient(app)
    resp = client.get("/healthz")
    assert resp.status_code == 200
    assert resp.json() == {"ok": True}


def test_ui_root_returns_html() -> None:
    client = TestClient(app)
    resp = client.get("/")
    assert resp.status_code == 200
    assert "text/html" in resp.headers.get("content-type", "")
    assert "SEBI &amp; NSE Compliance Planner" in resp.text
