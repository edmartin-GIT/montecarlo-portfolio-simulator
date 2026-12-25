import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient

sys.path.insert(0, str(Path(__file__).parent.parent))
import app as web
import market_data
import simulation

STATS = {"AAPL": (0.0004, 0.012), "MSFT": (0.0008, 0.015), "TSLA": (0.002, 0.04)}


def fake_download(tickers, **_):
    """Same shape as yfinance: (Price, Ticker) columns, alphabetical, NaN when unknown."""
    index = pd.bdate_range("2021-01-01", periods=1200, name="Date")
    data = {}
    for t in sorted(tickers):
        if t in STATS:
            z = np.random.default_rng(ord(t[0])).normal(*STATS[t], len(index))
            data[("Close", t)] = 100 * np.cumprod(1 + z)
        else:
            data[("Close", t)] = np.full(len(index), np.nan)
    return pd.DataFrame(data, index=index)


@pytest.fixture
def client(monkeypatch):
    market_data._cache.clear()
    monkeypatch.setattr(market_data.yf, "download", fake_download)
    return TestClient(web.app)


def post(client, *holdings, **extra):
    body = {"holdings": [{"ticker": t, "weight": w} for t, w in holdings], **extra}
    return client.post("/api/simulate", json=body)


def test_entry_order_does_not_change_the_portfolio(client):
    a = post(client, ("TSLA", 80), ("AAPL", 20)).json()
    b = post(client, ("AAPL", 20), ("TSLA", 80)).json()
    assert a["portfolio"] == pytest.approx(b["portfolio"])
    assert a["portfolio"]["daily_volatility"] > 3  # dominated by TSLA, as asked
    assert [x["ticker"] for x in a["assets"]] == ["TSLA", "AAPL"]


def test_missing_ticker_keeps_other_weights(client):
    r = post(client, ("AAPL", 40), ("NOPE", 40), ("TSLA", 20)).json()
    assert r["missing"] == ["NOPE"]
    assert [x["weight"] for x in r["assets"]] == pytest.approx([200 / 3, 100 / 3])


def test_repeated_ticker_is_combined(client):
    r = post(client, ("aapl", 50), ("AAPL ", 50)).json()
    assert len(r["assets"]) == 1 and r["assets"][0]["weight"] == pytest.approx(100)


@pytest.mark.parametrize("holdings,extra,status", [
    ([("NOPE", 100)], {}, 400),
    ([("AAPL", 90)], {}, 422),
    ([("<b>", 100)], {}, 422),
    ([], {}, 422),
    ([("AAPL", 100)], {"days": 5000}, 422),
    ([("AAPL", 100)], {"simulations": 10**9}, 422),
])
def test_bad_input_is_rejected(client, holdings, extra, status):
    assert post(client, *holdings, **extra).status_code == status


def test_yahoo_failure_is_a_clear_error(client, monkeypatch):
    def boom(*_, **__):
        raise RuntimeError("blocked")
    monkeypatch.setattr(market_data.yf, "download", boom)
    r = post(client, ("AAPL", 100))
    assert r.status_code == 502 and "Yahoo" in r.json()["detail"]


def test_prices_are_cached(client, monkeypatch):
    calls = []
    monkeypatch.setattr(
        market_data.yf, "download", lambda *a, **k: calls.append(1) or fake_download(*a, **k)
    )
    post(client, ("AAPL", 50), ("TSLA", 50))
    post(client, ("TSLA", 10), ("AAPL", 90))
    assert len(calls) == 1


def test_simulation_matches_lognormal_theory():
    mean, vol, days = 0.0006, 0.015, 252
    _, _, _, final = simulation.simulate_paths(
        mean, vol, days, 50000, 10000, np.random.default_rng(1)
    )
    assert np.median(final) == pytest.approx(10000 * np.exp(mean * days), rel=0.01)
    assert np.log(final).std() == pytest.approx(vol * np.sqrt(days), rel=0.01)


def test_average_result_compounds_the_average_daily_return():
    prices = fake_download(["TSLA"])["Close"]
    r = simulation.run(
        prices, [("TSLA", 100)], 10000, 252, 50000, 5, np.random.default_rng(1)
    )
    expected = 10000 * (1 + r["portfolio"]["daily_return"] / 100) ** 252
    assert r["results"]["mean"] == pytest.approx(expected, rel=0.02)


def test_summary_is_consistent(client):
    r = post(client, ("AAPL", 40), ("MSFT", 40), ("TSLA", 20), days=1260, simulations=50000).json()
    assert sum(s["probability"] for s in r["scenarios"]) == pytest.approx(100)
    assert sum(r["histogram"]["share"]) == pytest.approx(100)
    assert r["results"]["cvar"] <= r["results"]["var"] <= r["results"]["median"]
    assert r["bands"]["days"][0] == 0 and r["bands"]["days"][-1] == 1260
    assert min(abs(e - 10000) for e in r["histogram"]["edges"]) < 1e-6


def test_pages(client):
    assert client.get("/healthz").json() == {"ok": True}
    assert "Monte Carlo" in client.get("/").text
