"""MIMIR-9 Phase 15: Market Intelligence & Research Layer (pure read-only).

This module turns existing read models (live engine state, paper metrics and
active positions) into a deterministic, versioned, evidence-based snapshot for
research and UI display.

STRICT BOUNDARIES
-----------------
* No orders, no strategy/risk/Council/Oracle/HMM mutation.
* No database writes. Inputs are never modified.
* Missing/unavailable data is reported explicitly as ``unavailable``/``None``
  with data-quality flags; values are never fabricated or defaulted to zero.
* Trigger/evidence language is descriptive and informational only. The layer
  never emits a buy/sell recommendation or an executable instruction.
"""

from datetime import datetime, timezone
import math

from strategies.execution_rules import BULL, BEAR, execution_signal

SCHEMA_VERSION = "mimir.intelligence.v1"
MODE = "read_only"
STALE_AFTER_SECONDS = 90.0

DISCLAIMER = (
    "Informational research context only. This layer is read-only, never places "
    "orders, never changes strategy/risk/Council/Oracle/HMM settings, and is not "
    "trading advice."
)

# Research inputs surfaced by Phase 15. Public derivatives/orderbook context
# supplies funding_rate/open_interest/orderbook_imbalance when available; the
# remaining fields stay explicitly unavailable without a verified public source.
RESEARCH_FIELDS = (
    "funding_rate",
    "open_interest",
    "orderbook_imbalance",
    "onchain_flows",
    "news_events",
    "liquidations",
)

# Core live-engine fields required for a complete symbol card.
CORE_FIELDS = (
    "regime",
    "daily_close",
    "daily_ema20",
    "daily_atr14",
    "close",
    "low",
    "high",
    "rsi_5m",
    "ema20_5m",
)


def _finite(value):
    """Return a finite float or None (never NaN/inf in a JSON payload)."""
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _to_utc_datetime(now=None):
    if now is None:
        return datetime.now(timezone.utc)
    if isinstance(now, datetime):
        dt = now if now.tzinfo is not None else now.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc)
    return datetime.fromtimestamp(float(now), timezone.utc)


def _iso(now=None):
    return _to_utc_datetime(now).isoformat()


def _bool_or_none(value):
    return bool(value) if isinstance(value, bool) else None


def _research_context(derivatives=None):
    """Build explicit available/unavailable research fields."""
    source = derivatives if isinstance(derivatives, dict) else {}
    context = {}
    for field in RESEARCH_FIELDS:
        raw = source.get(field)
        value = raw
        if field in ("funding_rate", "open_interest", "orderbook_imbalance"):
            value = _finite(raw)
        elif raw is not None and not isinstance(raw, (dict, list, str, bool)):
            value = raw
        available = value is not None and value != "" and value != [] and value != {}
        context[field] = {
            "value": value if available else None,
            "status": "available" if available else "unavailable",
            "source": "derivatives_input" if available else None,
        }
    return context


def build_symbol_intelligence(pair, row, *, derivatives=None, now=None):
    """Build one symbol's read-only intelligence card.

    ``row`` is an engine-state entry. Missing fields are surfaced in
    ``data_quality`` instead of being fabricated.
    """
    row = dict(row or {})
    as_of = _iso(now)

    regime = row.get("regime")
    if regime not in (BULL, BEAR):
        regime = None

    daily_close = _finite(row.get("daily_close"))
    daily_ema20 = _finite(row.get("daily_ema20"))
    daily_atr14 = _finite(row.get("daily_atr14"))
    daily_dist_atr = _finite(row.get("daily_dist_atr"))
    close = _finite(row.get("close"))
    open_px = _finite(row.get("open"))
    high = _finite(row.get("high"))
    low = _finite(row.get("low"))
    rsi_5m = _finite(row.get("rsi_5m"))
    ema20_5m = _finite(row.get("ema20_5m"))
    ema_dist_pct = _finite(row.get("ema_dist_pct"))

    high_vol = _bool_or_none(row.get("high_vol"))
    sl_atr_mult = _finite(row.get("sl_atr_mult"))
    rsi_long = _finite(row.get("exec_rsi_long"))
    rsi_short = _finite(row.get("exec_rsi_short"))

    daily_atr_pct = None
    if daily_atr14 is not None and daily_close not in (None, 0):
        daily_atr_pct = (daily_atr14 / daily_close) * 100.0

    # Transparent condition checks (no composite/opaque score).
    above_ema = None
    if daily_close is not None and daily_ema20 is not None:
        above_ema = daily_close > daily_ema20

    checks = {
        "daily_close_above_ema20": above_ema,
        "high_vol_mode": high_vol,
        "rsi_below_long_threshold": (
            rsi_5m < rsi_long
            if rsi_5m is not None and rsi_long is not None else None
        ),
        "rsi_above_short_threshold": (
            rsi_5m > rsi_short
            if rsi_5m is not None and rsi_short is not None else None
        ),
        "bar_low_touched_ema20": (
            low <= ema20_5m if low is not None and ema20_5m is not None else None
        ),
        "bar_high_touched_ema20": (
            high >= ema20_5m if high is not None and ema20_5m is not None else None
        ),
    }

    # Re-evaluate the pure shared trigger rule from observed inputs. When any
    # required input is missing, report unknown rather than guessing.
    trigger_signal = None
    trigger_reason = ""
    if (regime is not None and rsi_5m is not None and low is not None
            and high is not None and ema20_5m is not None):
        trigger_signal, trigger_reason = execution_signal(
            regime, rsi_5m, low, high, ema20_5m,
            rsi_long=rsi_long if rsi_long is not None else 35,
            rsi_short=rsi_short if rsi_short is not None else 65,
        )
    state_map = {
        1: "long_pullback_trigger",
        -1: "short_pullback_trigger",
        0: "none",
    }
    trigger_state = state_map.get(trigger_signal, "unknown")

    evidence = []
    if regime is not None:
        evidence.append({
            "code": f"REGIME_{regime}",
            "detail": f"Locked daily regime is {regime}.",
        })
    if above_ema is not None:
        evidence.append({
            "code": "DAILY_CLOSE_ABOVE_EMA20" if above_ema else "DAILY_CLOSE_BELOW_EMA20",
            "detail": (
                f"Last closed daily close {daily_close:g} "
                f"{'above' if above_ema else 'below or equal to'} EMA20 {daily_ema20:g}."
            ),
        })
    if high_vol is not None:
        evidence.append({
            "code": "HIGH_VOL_MODE" if high_vol else "NORMAL_VOL_MODE",
            "detail": (
                "Daily ATR% is in the top quintile of its rolling 20-day range "
                "(wider RSI thresholds and stop)."
                if high_vol else
                "Daily ATR% is not in the top quintile of its rolling 20-day range."
            ),
        })
    if checks["rsi_below_long_threshold"] is True:
        evidence.append({
            "code": "RSI_BELOW_LONG_THRESHOLD",
            "detail": f"5M RSI {rsi_5m:.2f} is below {rsi_long:g}.",
        })
    if checks["rsi_above_short_threshold"] is True:
        evidence.append({
            "code": "RSI_ABOVE_SHORT_THRESHOLD",
            "detail": f"5M RSI {rsi_5m:.2f} is above {rsi_short:g}.",
        })
    if checks["bar_low_touched_ema20"] is True and regime == BULL:
        evidence.append({
            "code": "LOW_TOUCHED_EMA20",
            "detail": f"5M low {low:g} touched/pierced EMA20 {ema20_5m:g}.",
        })
    if checks["bar_high_touched_ema20"] is True and regime == BEAR:
        evidence.append({
            "code": "HIGH_TOUCHED_EMA20",
            "detail": f"5M high {high:g} touched/pierced EMA20 {ema20_5m:g}.",
        })
    if trigger_signal == 1:
        evidence.append({
            "code": "LONG_PULLBACK_TRIGGER",
            "detail": trigger_reason + " (descriptive only; no action taken).",
        })
    elif trigger_signal == -1:
        evidence.append({
            "code": "SHORT_PULLBACK_TRIGGER",
            "detail": trigger_reason + " (descriptive only; no action taken).",
        })
    elif trigger_signal == 0:
        evidence.append({
            "code": "NO_ACTIVE_TRIGGER",
            "detail": "No active 5M pullback trigger on the latest bar.",
        })

    # Missing core fields (only those that are required for a complete card).
    raw_checks = {
        "regime": regime,
        "daily_close": daily_close,
        "daily_ema20": daily_ema20,
        "daily_atr14": daily_atr14,
        "close": close,
        "low": low,
        "high": high,
        "rsi_5m": rsi_5m,
        "ema20_5m": ema20_5m,
    }
    missing_core = [f for f in CORE_FIELDS if raw_checks[f] is None]

    updated = _finite(row.get("updated"))
    stale = None
    if updated is not None:
        reference = _to_utc_datetime(now).timestamp()
        stale = (reference - updated) > STALE_AFTER_SECONDS

    context = _research_context(derivatives)
    unavailable_research = [f for f in RESEARCH_FIELDS
                            if context[f]["status"] == "unavailable"]

    if len(missing_core) == len(CORE_FIELDS):
        quality_status = "unavailable"
    elif missing_core:
        quality_status = "partial"
    else:
        quality_status = "ok"

    return {
        "pair": pair,
        "schema_version": SCHEMA_VERSION,
        "as_of": as_of,
        "read_only": True,
        "informational_only": True,
        "regime": regime,
        "high_vol_mode": high_vol,
        "thresholds": {
            "rsi_long": rsi_long,
            "rsi_short": rsi_short,
            "sl_atr_mult": sl_atr_mult,
        },
        "metrics": {
            "daily_close": daily_close,
            "daily_ema20": daily_ema20,
            "daily_atr14": daily_atr14,
            "daily_atr_pct": daily_atr_pct,
            "daily_dist_atr": daily_dist_atr,
            "open": open_px,
            "high": high,
            "low": low,
            "close": close,
            "rsi_5m": rsi_5m,
            "ema20_5m": ema20_5m,
            "ema_dist_pct": ema_dist_pct,
        },
        "checks": checks,
        "trigger": {
            "state": trigger_state,
            "signal": trigger_signal,
            "reason": trigger_reason,
            "action": "none",
        },
        "evidence": evidence,
        "research_context": context,
        "data_quality": {
            "status": quality_status,
            "missing_core_fields": missing_core,
            "unavailable_research_fields": unavailable_research,
            "last_updated": _iso(updated) if updated is not None else None,
            "stale": stale,
        },
    }


def _portfolio_view(metrics=None, positions=None):
    """Copy only read-only portfolio metrics/positions, never mutating them."""
    metrics = metrics if isinstance(metrics, dict) else {}
    out = {}
    for key in (
        "start_balance", "equity", "realized", "open_pnl", "daily_pnl",
        "daily_pnl_pct", "max_drawdown_pct", "peak_equity", "trades_taken",
        "wins", "losses", "win_rate_pct", "open_positions", "halted",
        "halt_reason", "day",
    ):
        if key in metrics:
            val = metrics[key]
            if isinstance(val, bool) or val is None or isinstance(val, str):
                out[key] = val
            else:
                out[key] = _finite(val)
    position_symbols = []
    if positions is not None:
        for p in list(positions):
            if isinstance(p, dict) and p.get("pair"):
                position_symbols.append(p["pair"])
    return {
        "metrics": out,
        "position_symbols": position_symbols,
        "status": "available" if metrics else "unavailable",
    }


def _attribution_view(portfolio_status):
    """Explicitly mark research attribution that the active pipeline lacks."""
    return {
        "strategy_paper_metrics": portfolio_status,
        "council": {
            "status": "unavailable",
            "reason": (
                "Active Phase 11 backtest stores council_score as NULL; "
                "Council is legacy/research code."
            ),
        },
        "oracle": {
            "status": "unavailable",
            "reason": (
                "Active Phase 11 backtest stores ml_prob as NULL; "
                "Oracle is a standalone research artifact."
            ),
        },
    }


def compute_changes(previous, current):
    """Ephemeral diff between two intelligence snapshots (no persistence)."""
    if not isinstance(previous, dict) or not isinstance(current, dict):
        return {"available": False, "events": []}
    prev_symbols = previous.get("symbols")
    curr_symbols = current.get("symbols")
    if not isinstance(prev_symbols, dict) or not isinstance(curr_symbols, dict):
        return {"available": False, "events": []}

    events = []
    for pair in curr_symbols:
        prev = prev_symbols.get(pair)
        curr = curr_symbols[pair]
        if not isinstance(prev, dict) or not isinstance(curr, dict):
            continue
        prev_trigger = (prev.get("trigger") or {}).get("state")
        curr_trigger = (curr.get("trigger") or {}).get("state")
        comparisons = (
            ("regime", prev.get("regime"), curr.get("regime")),
            ("high_vol_mode", prev.get("high_vol_mode"), curr.get("high_vol_mode")),
            ("trigger_state", prev_trigger, curr_trigger),
        )
        for field, old, new in comparisons:
            if old != new:
                events.append({
                    "pair": pair,
                    "field": field,
                    "from": old,
                    "to": new,
                })
    return {"available": True, "events": events}


def build_market_intelligence(state, *, metrics=None, positions=None,
                              derivatives=None, now=None, previous=None):
    """Build the full read-only market-intelligence snapshot."""
    state = state if isinstance(state, dict) else {}
    symbols = {}
    derivative_map = derivatives if isinstance(derivatives, dict) else {}
    for pair, row in state.items():
        sym_deriv = derivative_map.get(pair) if isinstance(derivative_map, dict) else None
        symbols[pair] = build_symbol_intelligence(
            pair, row, derivatives=sym_deriv, now=now)

    portfolio = _portfolio_view(metrics, positions)
    snapshot = {
        "schema_version": SCHEMA_VERSION,
        "mode": MODE,
        "as_of": _iso(now),
        "read_only": True,
        "informational_only": True,
        "disclaimer": DISCLAIMER,
        "symbols": symbols,
        "portfolio": portfolio,
        "research_attribution": _attribution_view(portfolio["status"]),
        "data_quality": {
            "symbol_count": len(symbols),
            "ok_symbols": [p for p, c in symbols.items()
                           if c["data_quality"]["status"] == "ok"],
            "stale_symbols": [p for p, c in symbols.items()
                              if c["data_quality"]["stale"] is True],
            "partial_symbols": [p for p, c in symbols.items()
                                if c["data_quality"]["status"] == "partial"],
            "unavailable_symbols": [p for p, c in symbols.items()
                                    if c["data_quality"]["status"] == "unavailable"],
        },
    }
    snapshot["changes"] = compute_changes(previous, snapshot)
    return snapshot
