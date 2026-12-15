"""Phase 15 public research-context provider tests (no real network)."""

import intelligence.research_context as rc
from intelligence.market_intelligence import build_market_intelligence
from intelligence.research_context import (
    ResearchContextCache,
    fetch_research_context,
    fetch_symbol_research_context,
)


def _fake_get_json(url, params=None, timeout=rc.DEFAULT_TIMEOUT):
    symbol = (params or {}).get("symbol", "")
    if url.endswith("/fapi/v1/premiumIndex"):
        return {"symbol": symbol, "lastFundingRate": "0.000123"}
    if url.endswith("/futures/data/openInterestHist"):
        return [{"symbol": symbol, "sumOpenInterestValue": "526324155.44"}]
    if url.endswith("/api/v3/depth"):
        # bid notional = 100*2 = 200, ask notional = 100*1 = 100
        # imbalance = (200 - 100) / (200 + 100) = 1/3
        return {
            "bids": [["100", "2"], ["99", "0"]],
            "asks": [["100", "1"]],
        }
    return None


def test_public_research_context_parses_real_endpoint_shapes(monkeypatch):
    monkeypatch.setattr(rc, "_get_json", _fake_get_json)
    ctx = fetch_symbol_research_context("SOL", timeout=1.0)
    assert ctx["funding_rate"] == 0.000123
    assert ctx["open_interest"] == 526324155.44
    assert abs(ctx["orderbook_imbalance"] - (1.0 / 3.0)) < 1e-9
    assert set(ctx) == {"funding_rate", "open_interest", "orderbook_imbalance"}


def test_public_research_context_handles_failures_and_bad_values(monkeypatch):
    def broken(url, params=None, timeout=rc.DEFAULT_TIMEOUT):
        if url.endswith("/fapi/v1/premiumIndex"):
            return {"lastFundingRate": "nan"}
        if url.endswith("/api/v3/depth"):
            return {"bids": [], "asks": []}
        raise RuntimeError("network down")

    monkeypatch.setattr(rc, "_get_json", broken)
    ctx = fetch_symbol_research_context("SOLUSDT", timeout=1.0)
    assert ctx == {}


def test_fetch_research_context_multiple_symbols(monkeypatch):
    monkeypatch.setattr(rc, "_get_json", _fake_get_json)
    ctx = fetch_research_context(["SOL", "XRP", "SOL"], timeout=1.0)
    assert set(ctx) == {"SOL", "XRP"}
    assert ctx["SOL"]["funding_rate"] == 0.000123
    assert ctx["XRP"]["open_interest"] == 526324155.44


def test_research_cache_uses_ttl_and_keeps_last_good_on_failure():
    calls = []
    now = [1000.0]

    def fetcher(pairs, timeout=rc.DEFAULT_TIMEOUT):
        calls.append((tuple(pairs), timeout))
        return {"SOL": {"funding_rate": 0.0001, "open_interest": 123.0,
                        "ignored_field": "x"}}

    cache = ResearchContextCache(ttl=60, timeout=2.0, fetcher=fetcher,
                                 clock=lambda: now[0])
    first = cache.refresh(["SOL"])
    assert first == {"SOL": {"funding_rate": 0.0001, "open_interest": 123.0}}
    assert cache.needs_refresh() is False

    # Snapshot is a copy and cannot mutate internal cache state.
    first["SOL"]["funding_rate"] = 99.0
    assert cache.snapshot()["SOL"]["funding_rate"] == 0.0001

    now[0] += 61.0
    assert cache.needs_refresh() is True

    def failing_fetcher(pairs, timeout=rc.DEFAULT_TIMEOUT):
        raise RuntimeError("outage")

    cache._fetcher = failing_fetcher
    after_failure = cache.refresh(["SOL"])
    assert after_failure == {"SOL": {"funding_rate": 0.0001, "open_interest": 123.0}}
    assert len(calls) == 1


def test_research_context_feeds_intelligence_snapshot(monkeypatch):
    monkeypatch.setattr(rc, "_get_json", _fake_get_json)
    derivatives = fetch_research_context(["SOL"], timeout=1.0)
    state = {
        "SOL": {
            "regime": "BULL", "daily_close": 110.0, "daily_ema20": 100.0,
            "daily_atr14": 5.0, "daily_dist_atr": 2.0, "high_vol": False,
            "sl_atr_mult": 1.5, "exec_rsi_long": 35, "exec_rsi_short": 65,
            "close": 100.5, "open": 100.0, "high": 101.0, "low": 99.0,
            "rsi_5m": 30.0, "ema20_5m": 100.0, "ema_dist_pct": 0.5,
            "signal": 1, "signal_reason": "trigger", "updated": 1000.0,
        }
    }
    snap = build_market_intelligence(
        state, metrics={}, derivatives=derivatives, now=1000.0)
    rc_ctx = snap["symbols"]["SOL"]["research_context"]
    assert rc_ctx["funding_rate"]["status"] == "available"
    assert rc_ctx["open_interest"]["status"] == "available"
    assert rc_ctx["orderbook_imbalance"]["status"] == "available"
    for field in ("onchain_flows", "news_events", "liquidations"):
        assert rc_ctx[field]["status"] == "unavailable"
        assert rc_ctx[field]["value"] is None
