"""Phase 15 public research-context provider tests (no real network)."""

import intelligence.research_context as rc
from intelligence.market_intelligence import build_market_intelligence
from intelligence.research_context import (
    LiquidationTracker,
    ResearchContextCache,
    fetch_news_events,
    fetch_onchain_flows,
    fetch_research_context,
    fetch_symbol_research_context,
    parse_liquidation_event,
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


def _fake_onchain(pair, timeout=rc.DEFAULT_TIMEOUT):
    return {
        "source": "test_onchain",
        "metric": "transactions_24h",
        "window_seconds": 86400,
        "transactions": 42,
        "observed_at": "2026-01-01T00:00:00+00:00",
    }


def _fake_news(pairs, timeout=rc.DEFAULT_TIMEOUT):
    return {
        "SOL": [{
            "source": "TestFeed",
            "title": "Solana test headline",
            "link": "https://example.com/sol",
            "published": "Wed, 01 Jan 2026 00:00:00 +0000",
            "summary": "SOL summary",
        }]
    }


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
    monkeypatch.setattr(rc, "fetch_onchain_flows", _fake_onchain)
    monkeypatch.setattr(rc, "fetch_news_events", _fake_news)
    ctx = fetch_research_context(["SOL", "XRP", "SOL"], timeout=1.0)
    assert set(ctx) == {"SOL", "XRP"}
    assert ctx["SOL"]["funding_rate"] == 0.000123
    assert ctx["XRP"]["open_interest"] == 526324155.44
    assert ctx["SOL"]["onchain_flows"]["transactions"] == 42
    assert ctx["SOL"]["news_events"][0]["title"] == "Solana test headline"
    assert "news_events" not in ctx["XRP"]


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
    monkeypatch.setattr(rc, "fetch_onchain_flows", _fake_onchain)
    monkeypatch.setattr(rc, "fetch_news_events", _fake_news)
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
    ctx = snap["symbols"]["SOL"]["research_context"]
    for field in ("funding_rate", "open_interest", "orderbook_imbalance",
                  "onchain_flows", "news_events"):
        assert ctx[field]["status"] == "available"
        assert ctx[field]["value"] is not None
    assert ctx["liquidations"]["status"] == "unavailable"
    assert ctx["liquidations"]["value"] is None


def test_onchain_flows_use_real_public_chain_payloads(monkeypatch):
    def fake_post(url, payload, timeout=rc.DEFAULT_TIMEOUT):
        if url == rc.SOLANA_RPC:
            return {"result": [{
                "numTransactions": 1200, "numNonVoteTransactions": 1100,
                "samplePeriodSecs": 60, "slot": 481922180,
            }]}
        if "ripple" in url or "xrplcluster" in url:
            return {"result": {"status": "success", "ledger": {
                "ledger_index": 109032716, "validated": True,
                "transactions": [
                    {"TransactionType": "Payment", "Amount": "1500000"},
                    {"TransactionType": "Payment", "Amount": "500000"},
                    {"TransactionType": "OfferCreate"},
                ],
            }}}
        return None

    def fake_get(url, params=None, timeout=rc.DEFAULT_TIMEOUT):
        if url.endswith("/cardano/stats"):
            return {"data": {"transactions_24h": 25894, "blocks_24h": 4185}}
        if url.endswith("/stellar/stats"):
            return {"data": {
                "transactions_24h": 4357744, "operations_24h": 8428592,
                "successful_transactions_24h": 3108228, "ledgers_24h": 17278,
            }}
        return None

    monkeypatch.setattr(rc, "_post_json", fake_post)
    monkeypatch.setattr(rc, "_get_json", fake_get)

    sol = fetch_onchain_flows("SOL", timeout=1.0)
    assert sol["source"] == "solana_rpc"
    assert sol["transactions"] == 1200
    assert sol["window_seconds"] == 60

    xrp = fetch_onchain_flows("XRP", timeout=1.0)
    assert xrp["source"] == "xrpl_rpc"
    assert xrp["transactions"] == 3
    assert xrp["payments"] == 2
    assert xrp["payment_volume_xrp"] == 2.0
    assert xrp["validated"] is True

    ada = fetch_onchain_flows("ADA", timeout=1.0)
    assert ada["source"] == "blockchair_cardano"
    assert ada["transactions"] == 25894
    assert ada["blocks"] == 4185

    xlm = fetch_onchain_flows("XLM", timeout=1.0)
    assert xlm["source"] == "blockchair_stellar"
    assert xlm["transactions"] == 4357744
    assert xlm["operations"] == 8428592
    assert xlm["successful_transactions"] == 3108228


def test_news_events_parse_and_match_real_rss_shape(monkeypatch):
    rss = b"""<?xml version="1.0" encoding="UTF-8"?>
    <rss><channel>
      <item>
        <title>Solana upgrade goes live</title>
        <link>https://example.com/solana</link>
        <pubDate>Wed, 01 Jan 2026 00:00:00 +0000</pubDate>
        <description>SOL traders watch the upgrade.</description>
      </item>
      <item>
        <title>Ripple wins a new partner</title>
        <link>https://example.com/xrp</link>
        <pubDate>Wed, 01 Jan 2026 00:01:00 +0000</pubDate>
        <description>XRP payment volume rises.</description>
      </item>
      <item>
        <title>Bitcoin market update</title>
        <link>https://example.com/btc</link>
        <pubDate>Wed, 01 Jan 2026 00:02:00 +0000</pubDate>
        <description>No altcoin mention.</description>
      </item>
    </channel></rss>"""

    def fake_get_bytes(url, timeout=rc.DEFAULT_TIMEOUT):
        if url == rc.NEWS_FEEDS[0][1]:
            return rss
        return None

    monkeypatch.setattr(rc, "_get_bytes", fake_get_bytes)
    news = fetch_news_events(["SOL", "XRP", "ADA"], timeout=1.0)
    assert set(news) == {"SOL", "XRP"}
    assert news["SOL"][0]["title"] == "Solana upgrade goes live"
    assert news["SOL"][0]["source"] == "CoinDesk"
    assert news["XRP"][0]["title"] == "Ripple wins a new partner"


def test_liquidation_event_parsing_and_rolling_aggregation():
    event = parse_liquidation_event({
        "e": "forceOrder", "E": 1000000,
        "o": {"s": "SOLUSDT", "S": "SELL", "q": "2", "p": "100",
              "ap": "99", "z": "1.5", "T": 999000},
    })
    assert event["symbol"] == "SOL"
    assert event["side"] == "LONG"
    assert abs(event["notional_usd"] - 148.5) < 1e-9
    assert event["timestamp"] == 999000.0

    tracker = LiquidationTracker(window_seconds=3600)
    assert tracker.ingest({
        "o": {"s": "SOLUSDT", "S": "SELL", "z": "1.5", "ap": "99", "T": 999000},
    }, now=1_000_000.0) is True
    assert tracker.ingest({
        "o": {"s": "SOLUSDT", "S": "BUY", "z": "1", "ap": "100", "T": 999000},
    }, now=1_000_000.0) is True
    assert tracker.ingest({"o": {"s": "SOLUSDT", "S": "SELL"}}, now=1_000_000.0) is False

    snap = tracker.snapshot(["SOL"], now=1_000_000.0)
    assert snap["SOL"]["events"] == 2
    assert snap["SOL"]["long_liquidations_usd"] == 148.5
    assert snap["SOL"]["short_liquidations_usd"] == 100.0
    assert snap["SOL"]["total_liquidations_usd"] == 248.5

    # Older events are pruned from the rolling window.
    assert tracker.snapshot(["SOL"], now=1_000_000.0 + 3601) == {}


def test_liquidation_tracker_reports_connected_stream_with_zero_events():
    tracker = LiquidationTracker(window_seconds=3600)
    # A disconnected stream reports no context at all (honest unavailable).
    assert tracker.snapshot(["SOL", "XRP"], now=1_000_000.0,
                            include_empty=True) == {}

    tracker.set_connected(True, now=1_000_000.0)
    snap = tracker.snapshot(["SOL", "XRP"], now=1_000_000.0, include_empty=True)
    assert set(snap) == {"SOL", "XRP"}
    for symbol in ("SOL", "XRP"):
        assert snap[symbol]["events"] == 0
        assert snap[symbol]["total_liquidations_usd"] == 0.0
        assert snap[symbol]["stream_connected"] is True

    tracker.ingest({
        "o": {"s": "SOLUSDT", "S": "SELL", "z": "2", "ap": "100",
              "T": 999_500},
    }, now=1_000_000.0)
    snap = tracker.snapshot(["SOL"], now=1_000_000.0, include_empty=True)
    assert snap["SOL"]["events"] == 1
    assert snap["SOL"]["stream_connected"] is True
    assert snap["SOL"]["last_event_at"] is not None

    tracker.set_connected(False, now=1_000_000.0)
    snap = tracker.snapshot(["SOL"], now=1_000_000.0, include_empty=True)
    assert snap["SOL"]["stream_connected"] is False
