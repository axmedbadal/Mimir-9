"""Phase 16 research-conditioned entry filter tests (no real network)."""

from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

import data.fetcher as fetcher
import paper_trader as pt
from config import settings
from risk.research_filters import (
    evaluate_entry_filters,
    funding_blocked_indices,
    funding_veto,
    liquidation_veto,
    resolve_filter_config,
)


def _ns(**kw):
    base = dict(
        PHASE16_ENABLED=True,
        PHASE16_FUNDING_FILTER_ENABLED=True,
        PHASE16_FUNDING_LONG_MIN=0.0,
        PHASE16_FUNDING_SHORT_MAX=0.0,
        PHASE16_LIQUIDATION_FILTER_ENABLED=False,
        PHASE16_LIQUIDATION_CASCADE_USD=5_000_000.0,
    )
    base.update(kw)
    return SimpleNamespace(**base)


def test_missing_master_switch_is_off_and_disabled_config_blocks_nothing():
    cfg = resolve_filter_config(settings_obj=SimpleNamespace())
    assert cfg["enabled"] is False
    assert cfg["funding_enabled"] is False
    assert cfg["liquidation_enabled"] is False
    ctx = {"funding_rate": -0.05, "liquidations": {
        "stream_connected": True, "long_liquidations_usd": 1e12}}
    assert evaluate_entry_filters("SOL", 1, ctx, settings_obj=SimpleNamespace()) == (True, "")
    # Settings enable the validated funding filter after walk-forward validation.
    assert resolve_filter_config(settings_obj=settings)["enabled"] is True
    # Explicit disabled config blocks nothing regardless of bad context.
    assert evaluate_entry_filters(
        "SOL", 1, ctx, overrides={"enabled": False, "liquidation_enabled": True}) == (True, "")


def test_funding_alignment_vetoes_opposing_sign_entries():
    ns = _ns()
    # LONG blocked by negative funding; allowed at zero/positive.
    assert funding_veto(1, -0.0001)[0] is True
    assert funding_veto(1, -0.0001)[1].find("funding_regime") >= 0
    assert funding_veto(1, 0.0)[0] is False
    assert funding_veto(1, 0.0001)[0] is False
    # SHORT blocked by positive funding; allowed at zero/negative.
    assert funding_veto(-1, 0.0001)[0] is True
    assert funding_veto(-1, 0.0)[0] is False
    assert funding_veto(-1, -0.0001)[0] is False
    # Missing / non-finite funding fails open.
    for missing in (None, "", "nan", float("nan"), float("inf"), True):
        assert funding_veto(1, missing) == (False, "")
        assert funding_veto(-1, missing) == (False, "")

    assert evaluate_entry_filters("SOL", 1, {"funding_rate": -0.0001},
                                  settings_obj=ns)[0] is False
    allowed, reason = evaluate_entry_filters(
        "SOL", -1, {"funding_rate": 0.0001}, settings_obj=ns)
    assert allowed is False and reason.startswith("SOL: funding_regime")
    assert evaluate_entry_filters("SOL", 1, {}, settings_obj=ns) == (True, "")
    assert evaluate_entry_filters(
        "SOL", 1, {"funding_rate": {"status": "unavailable", "value": None}},
        settings_obj=ns) == (True, "")
    assert evaluate_entry_filters(
        "SOL", 1, {"funding_rate": {"status": "available", "value": 0.0002}},
        settings_obj=ns) == (True, "")

    # Overrides allow tuning without mutating settings.
    assert evaluate_entry_filters(
        "SOL", 1, {"funding_rate": 0.0001},
        overrides={"enabled": True, "funding_long_min": 0.0002})[0] is False
    assert evaluate_entry_filters(
        "SOL", -1, {"funding_rate": -0.00005},
        overrides={"enabled": True, "funding_short_max": -0.0001})[0] is False


def test_liquidation_cascade_veto_is_live_only_and_fail_open():
    cfg = _ns(PHASE16_LIQUIDATION_FILTER_ENABLED=True,
              PHASE16_LIQUIDATION_CASCADE_USD=5_000_000.0)
    liq = {"stream_connected": True, "long_liquidations_usd": 6_000_000.0,
           "short_liquidations_usd": 7_000_000.0}
    blocked, reason = liquidation_veto(1, liq)
    assert blocked is True and "LONG liquidation cascade" in reason
    blocked, reason = liquidation_veto(-1, liq)
    assert blocked is True and "SHORT liquidation squeeze" in reason
    # Below threshold, missing, or disconnected stream fails open.
    assert liquidation_veto(1, {"stream_connected": True,
                                "long_liquidations_usd": 1_000_000.0})[0] is False
    assert liquidation_veto(1, {"stream_connected": False,
                                "long_liquidations_usd": 99_000_000.0})[0] is False
    assert liquidation_veto(1, None)[0] is False
    assert evaluate_entry_filters(
        "SOL", 1, {"funding_rate": 0.0001, "liquidations": liq},
        settings_obj=cfg)[0] is False
    # Default settings keep the unvalidated liquidation filter OFF.
    default_cfg = _ns(PHASE16_LIQUIDATION_FILTER_ENABLED=False)
    assert evaluate_entry_filters(
        "SOL", 1, {"funding_rate": 0.0001, "liquidations": liq},
        settings_obj=default_cfg) == (True, "")


def test_funding_blocked_indices_align_and_fail_open():
    cfg = resolve_filter_config(
        overrides={"enabled": True, "funding_enabled": True},
        settings_obj=SimpleNamespace())
    idx = pd.date_range("2026-01-01", periods=6, freq="5min", tz="UTC")
    signals = pd.Series([1, -1, 1, -1, 0, 1], index=idx)
    funding = pd.Series([-0.0001, 0.0001, 0.0001, -0.0001, np.nan, np.nan],
                        index=idx)
    assert funding_blocked_indices(signals, funding, cfg) == {0, 1}
    disabled = resolve_filter_config(overrides={"enabled": False},
                                     settings_obj=SimpleNamespace())
    assert funding_blocked_indices(signals, funding, disabled) == set()
    with pytest.raises(ValueError):
        funding_blocked_indices(signals, funding.iloc[:-1], cfg)


def test_fetch_funding_history_parses_paginated_public_payload(monkeypatch):
    calls = []

    class Resp:
        def __init__(self, payload):
            self._payload = payload

        def raise_for_status(self):
            return None

        def json(self):
            return self._payload

    page1 = [{"fundingTime": 1000 + i, "fundingRate": "0.0001"} for i in range(1000)]
    page2 = [{"fundingTime": 2000, "fundingRate": "-0.0002"},
             {"fundingTime": 2001, "fundingRate": "0.00005"}]

    def fake_get(url, params=None, timeout=15.0):
        calls.append((url, dict(params or {})))
        return Resp(page1 if len(calls) == 1 else page2)

    monkeypatch.setattr(fetcher.requests, "get", fake_get)
    df = fetcher.fetch_funding_history("SOL/USDT", start_ms=0, end_ms=10_000)
    assert list(df.columns) == ["fundingRate"]
    assert len(df) == 1002
    assert calls[0][0].endswith("/fapi/v1/fundingRate")
    assert calls[0][1]["symbol"] == "SOLUSDT"
    assert calls[1][1]["startTime"] == 1000 + 999 + 1
    assert df.iloc[-1]["fundingRate"] == pytest.approx(0.00005)


def test_paper_trader_tick_applies_phase16_guard(monkeypatch):
    monkeypatch.setattr(settings, "BINANCE_TESTNET_API_KEY", "")
    monkeypatch.setattr(settings, "BINANCE_TESTNET_SECRET", "")
    monkeypatch.setattr(settings, "PHASE16_ENABLED", True)
    monkeypatch.setattr(settings, "PHASE16_FUNDING_FILTER_ENABLED", True)
    monkeypatch.setattr(settings, "PHASE16_FUNDING_LONG_MIN", 0.0)
    monkeypatch.setattr(settings, "PHASE16_FUNDING_SHORT_MAX", 0.0)
    monkeypatch.setattr(settings, "PHASE16_LIQUIDATION_FILTER_ENABLED", False)

    t = pt.PaperTrader(symbols=["SOL/USDT"], position_usd=10.0)
    sym = "SOL/USDT"
    t._last_daily_refresh = 1e12
    t._refresh_research_context = lambda: None
    t._trigger = lambda s: (1, "LONG trigger")
    opened = []
    t._open = lambda s, side: opened.append((s, side))
    t._mark_equity = lambda prices: None
    t._circuit_breaker = lambda: None
    t.scan_5m = lambda s: t.scan.__setitem__(
        s, {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0})

    t._research_ctx = {sym: {"funding_rate": -0.0001}}
    t.tick()
    assert opened == []
    assert any("BLOCKED (Phase 16)" in line for line in t.alerts)

    t.alerts.clear()
    t._research_ctx = {sym: {"funding_rate": 0.0001}}
    t.tick()
    assert opened == [(sym, 1)]
