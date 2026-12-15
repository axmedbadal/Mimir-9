"""Phase 15 read-only market intelligence tests (no network, no DB writes)."""

import copy
import json

from intelligence.market_intelligence import (
    SCHEMA_VERSION, STALE_AFTER_SECONDS,
    build_market_intelligence, build_symbol_intelligence, compute_changes,
)


def _row(**overrides):
    row = {
        "regime": "BULL",
        "daily_close": 110.0,
        "daily_ema20": 100.0,
        "daily_atr14": 5.0,
        "daily_dist_atr": 2.0,
        "high_vol": False,
        "sl_atr_mult": 1.5,
        "exec_rsi_long": 35,
        "exec_rsi_short": 65,
        "close": 100.5,
        "open": 100.0,
        "high": 101.0,
        "low": 99.0,
        "rsi_5m": 30.0,
        "ema20_5m": 100.0,
        "ema_dist_pct": 0.5,
        "signal": 1,
        "signal_reason": "BULL + RSI<35 + touched EMA20",
        "updated": 1000.0,
    }
    row.update(overrides)
    return row


def test_symbol_card_is_versioned_read_only_and_does_not_mutate_input():
    row = _row()
    before = copy.deepcopy(row)
    card = build_symbol_intelligence("SOL", row, now=1000.0)

    assert row == before
    assert card["schema_version"] == SCHEMA_VERSION
    assert card["read_only"] is True
    assert card["informational_only"] is True
    assert card["as_of"] == "1970-01-01T00:16:40+00:00"
    assert card["trigger"]["state"] == "long_pullback_trigger"
    assert card["trigger"]["signal"] == 1
    assert card["trigger"]["action"] == "none"
    assert card["metrics"]["daily_atr_pct"] == 5.0 / 110.0 * 100.0
    assert card["checks"]["daily_close_above_ema20"] is True
    codes = [e["code"] for e in card["evidence"]]
    for expected in ("REGIME_BULL", "DAILY_CLOSE_ABOVE_EMA20",
                     "NORMAL_VOL_MODE", "RSI_BELOW_LONG_THRESHOLD",
                     "LOW_TOUCHED_EMA20", "LONG_PULLBACK_TRIGGER"):
        assert expected in codes
    # JSON-safe (no NaN/inf/numpy scalars)
    json.dumps(card, allow_nan=False)


def test_high_vol_thresholds_and_bear_short_trigger_use_provided_rules():
    # high-vol thresholds are 30/70; RSI 69 must NOT satisfy the short rule
    row = _row(
        regime="BEAR", high_vol=True, exec_rsi_long=30, exec_rsi_short=70,
        sl_atr_mult=2.0, rsi_5m=69.0, low=99.0, high=100.5, ema20_5m=100.0,
    )
    card = build_symbol_intelligence("SOL", row, now=1000.0)
    assert card["trigger"]["state"] == "none"
    assert card["checks"]["rsi_above_short_threshold"] is False
    assert card["thresholds"] == {
        "rsi_long": 30.0, "rsi_short": 70.0, "sl_atr_mult": 2.0}
    assert any(e["code"] == "HIGH_VOL_MODE" for e in card["evidence"])

    row["rsi_5m"] = 71.0
    card = build_symbol_intelligence("SOL", row, now=1000.0)
    assert card["trigger"]["state"] == "short_pullback_trigger"
    codes = [e["code"] for e in card["evidence"]]
    assert "RSI_ABOVE_SHORT_THRESHOLD" in codes
    assert "HIGH_TOUCHED_EMA20" in codes
    assert "SHORT_PULLBACK_TRIGGER" in codes


def test_unavailable_inputs_are_explicit_and_never_fabricated():
    card = build_symbol_intelligence(
        "XRP", {}, derivatives={"funding_rate": 0.0001, "news_events": []},
        now=1000.0)
    assert card["regime"] is None
    assert card["high_vol_mode"] is None
    assert card["metrics"]["daily_atr_pct"] is None
    assert card["trigger"]["state"] == "unknown"
    assert card["data_quality"]["status"] == "unavailable"
    assert set(card["data_quality"]["missing_core_fields"]) >= {
        "regime", "daily_close", "daily_ema20", "daily_atr14",
        "close", "low", "high", "rsi_5m", "ema20_5m",
    }
    ctx = card["research_context"]
    assert ctx["funding_rate"]["status"] == "available"
    assert ctx["funding_rate"]["value"] == 0.0001
    for field in ("open_interest", "orderbook_imbalance", "onchain_flows",
                  "news_events", "liquidations"):
        assert ctx[field]["status"] == "unavailable"
        assert ctx[field]["value"] is None
    assert card["data_quality"]["unavailable_research_fields"]


def test_stale_detection_is_transparent():
    fresh = build_symbol_intelligence("SOL", _row(updated=1000.0), now=1050.0)
    assert fresh["data_quality"]["stale"] is False
    stale = build_symbol_intelligence(
        "SOL", _row(updated=1000.0), now=1000.0 + STALE_AFTER_SECONDS + 1)
    assert stale["data_quality"]["stale"] is True
    unknown = build_symbol_intelligence("SOL", _row(updated=None), now=1050.0)
    assert unknown["data_quality"]["stale"] is None
    assert unknown["data_quality"]["last_updated"] is None


def test_market_snapshot_changes_portfolio_and_attribution():
    state = {
        "SOL": _row(),
        "XRP": _row(regime="BEAR", rsi_5m=50.0, low=99.5, high=100.5,
                    signal=0),
    }
    metrics = {
        "equity": 10010.0, "realized": 10.0, "trades_taken": 1,
        "win_rate_pct": 100.0, "halted": False, "halt_reason": None,
    }
    positions = [{"pair": "SOL", "side": "LONG"}]
    before_metrics = copy.deepcopy(metrics)

    snap = build_market_intelligence(
        state, metrics=metrics, positions=positions, now=1000.0)
    assert snap["schema_version"] == SCHEMA_VERSION
    assert snap["mode"] == "read_only"
    assert snap["read_only"] is True
    assert snap["changes"] == {"available": False, "events": []}
    assert set(snap["symbols"]) == {"SOL", "XRP"}
    assert snap["portfolio"]["status"] == "available"
    assert snap["portfolio"]["metrics"]["equity"] == 10010.0
    assert snap["portfolio"]["position_symbols"] == ["SOL"]
    assert metrics == before_metrics
    assert snap["research_attribution"]["council"]["status"] == "unavailable"
    assert snap["research_attribution"]["oracle"]["status"] == "unavailable"
    assert snap["data_quality"]["ok_symbols"] == ["SOL", "XRP"]
    json.dumps(snap, allow_nan=False)

    changed = copy.deepcopy(state)
    changed["SOL"]["regime"] = "BEAR"
    changed["SOL"]["high_vol"] = True
    snap2 = build_market_intelligence(
        changed, metrics=metrics, positions=positions, now=1005.0,
        previous=snap)
    assert snap2["changes"]["available"] is True
    fields = {(e["pair"], e["field"]) for e in snap2["changes"]["events"]}
    assert ("SOL", "regime") in fields
    assert ("SOL", "high_vol_mode") in fields
    assert ("SOL", "trigger_state") in fields

    # no metrics/positions -> explicit unavailable status
    empty = build_market_intelligence(state, now=1000.0)
    assert empty["portfolio"]["status"] == "unavailable"
    assert empty["research_attribution"]["strategy_paper_metrics"] == "unavailable"


def test_compute_changes_handles_missing_snapshots():
    assert compute_changes(None, None) == {"available": False, "events": []}
    assert compute_changes({"symbols": {}}, {"symbols": {}}) == {
        "available": True, "events": []}
