"""Read-only season browsing uses the existing authenticated TBA client."""

import asyncio

import httpx
import pytest

from web import tba


def test_directory_filters_and_orders_without_loading_matches(monkeypatch):
    async def fetch(endpoint):
        assert endpoint == "/events/2026/simple"
        return [
            {"key": "2026none", "year": 2026, "name": "No date"},
            {"key": "2026b", "year": 2026, "name": "B", "start_date": "2026-03-01"},
            {"key": "2026a", "year": 2026, "name": "A", "start_date": "2026-03-01",
             "city": "Houston", "state_prov": None, "country": "USA", "district": {}},
            {"key": "2025wrong", "year": 2025},
            {"year": 2026},
        ]

    monkeypatch.setattr(tba, "tba_get", fetch)
    events = asyncio.run(tba.get_year_events(2026))
    assert [row["event_key"] for row in events] == ["2026a", "2026b", "2026none"]
    assert events[0]["location"] == "Houston, USA"
    assert "district" not in events[0]


def test_directory_rejects_invalid_year_and_hides_provider_errors(monkeypatch):
    pytest.importorskip("fastapi")
    from fastapi import HTTPException, Response
    from web.scouting.api import event_directory

    async def fetch(year):
        assert year == 2026
        raise httpx.ReadTimeout("private diagnostic")

    monkeypatch.setattr(tba, "get_year_events", fetch)
    for year, status in [(0, 400), (9999, 400), (2026, 502)]:
        with pytest.raises(HTTPException) as exc:
            asyncio.run(event_directory(year, Response()))
        assert exc.value.status_code == status
        assert "private diagnostic" not in exc.value.detail
