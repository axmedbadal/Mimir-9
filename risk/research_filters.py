"""MIMIR-9 Phase 16: research-conditioned ENTRY risk filters (config-gated).

These filters are pure vetoes on NEW entries layered on top of the Phase 11 /
14.2 strategy.  They are never signal generators, never resize positions, and
never modify exit logic, stops, circuit breakers, or any Phase 15 read-only
research output.

Design rules:
  * Master switch ``PHASE16_ENABLED`` defaults to False; when off every helper
    returns "allowed" immediately (exact Phase 11/14.2 baseline behavior).
  * Missing or non-finite research data FAILS OPEN: an endpoint outage must
    never silently halt trading.
  * The funding-regime alignment filter is walk-forward validated against the
    baseline with real settled Binance funding history
    (``scripts/run_phase16.py``).
  * The liquidation-cascade veto is live-only because no keyless historical
    liquidation tape exists; it is therefore disabled by default and its
    ``validated`` flag is False until a real historical source is verified.
"""

import math

import numpy as np

from config import settings

DEFAULT_FUNDING_LONG_MIN = 0.0
DEFAULT_FUNDING_SHORT_MAX = 0.0
DEFAULT_LIQUIDATION_CASCADE_USD = 5_000_000.0


def _finite(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def resolve_filter_config(overrides=None, settings_obj=None):
    """Build the effective Phase 16 filter config from settings + overrides.

    Overrides are used by backtests/scripts to evaluate a filter without
    mutating global settings.  Sub-filters are always gated by the master
    ``enabled`` switch.
    """
    s = settings_obj or settings
    enabled = bool(getattr(s, "PHASE16_ENABLED", False))
    cfg = {
        "enabled": enabled,
        "funding_enabled": bool(getattr(s, "PHASE16_FUNDING_FILTER_ENABLED", True)),
        "funding_long_min": float(getattr(s, "PHASE16_FUNDING_LONG_MIN",
                                          DEFAULT_FUNDING_LONG_MIN)),
        "funding_short_max": float(getattr(s, "PHASE16_FUNDING_SHORT_MAX",
                                           DEFAULT_FUNDING_SHORT_MAX)),
        "liquidation_enabled": bool(getattr(s, "PHASE16_LIQUIDATION_FILTER_ENABLED",
                                            False)),
        "liquidation_cascade_usd": float(getattr(
            s, "PHASE16_LIQUIDATION_CASCADE_USD", DEFAULT_LIQUIDATION_CASCADE_USD)),
        "liquidation_validated": False,
    }
    if overrides:
        for key in ("enabled", "funding_enabled", "liquidation_enabled",
                    "funding_long_min", "funding_short_max",
                    "liquidation_cascade_usd"):
            if key in overrides:
                cfg[key] = overrides[key]
        cfg["enabled"] = bool(cfg["enabled"])
        cfg["funding_enabled"] = bool(cfg["funding_enabled"])
        cfg["liquidation_enabled"] = bool(cfg["liquidation_enabled"])
        cfg["funding_long_min"] = float(cfg["funding_long_min"])
        cfg["funding_short_max"] = float(cfg["funding_short_max"])
        cfg["liquidation_cascade_usd"] = float(cfg["liquidation_cascade_usd"])
    cfg["funding_enabled"] = cfg["enabled"] and cfg["funding_enabled"]
    cfg["liquidation_enabled"] = cfg["enabled"] and cfg["liquidation_enabled"]
    return cfg


def _extract_rate(raw):
    """Accept a raw rate or a Phase 15 {'status','value'} field."""
    if isinstance(raw, dict):
        if raw.get("status") != "available":
            return None
        raw = raw.get("value")
    return _finite(raw)


def funding_veto(side, funding_rate, long_min=DEFAULT_FUNDING_LONG_MIN,
                 short_max=DEFAULT_FUNDING_SHORT_MAX):
    """Return (blocked, reason) for funding-regime alignment.

    LONG entries need funding >= long_min (not negative).
    SHORT entries need funding <= short_max (not positive).
    Missing/non-finite funding never blocks (fail-open).
    """
    rate = _finite(funding_rate)
    if rate is None or side not in (1, -1):
        return False, ""
    if side == 1 and rate < float(long_min):
        return True, (f"funding_regime: LONG requires funding >= {float(long_min):+.6f}, "
                      f"got {rate:+.6f}")
    if side == -1 and rate > float(short_max):
        return True, (f"funding_regime: SHORT requires funding <= {float(short_max):+.6f}, "
                      f"got {rate:+.6f}")
    return False, ""


def liquidation_veto(side, liquidation_context, cascade_usd=DEFAULT_LIQUIDATION_CASCADE_USD):
    """Return (blocked, reason) for a live liquidation cascade in the trade's direction.

    LONG entries are blocked when rolling LONG liquidations exceed the
    threshold (forced selling cascade); SHORT entries when rolling SHORT
    liquidations exceed it (short squeeze).  If the public force-order stream
    is unavailable or not connected, fail-open.
    """
    if side not in (1, -1) or not isinstance(liquidation_context, dict):
        return False, ""
    if not liquidation_context.get("stream_connected"):
        return False, ""
    threshold = _finite(cascade_usd)
    if threshold is None or threshold <= 0:
        return False, ""
    key = "long_liquidations_usd" if side == 1 else "short_liquidations_usd"
    value = _finite(liquidation_context.get(key))
    if value is None or value < threshold:
        return False, ""
    tag = "LONG liquidation cascade" if side == 1 else "SHORT liquidation squeeze"
    return True, (f"liquidation_cascade: {tag} ${value:,.0f} >= "
                  f"${threshold:,.0f}")


def evaluate_entry_filters(symbol, side, research_context=None, settings_obj=None,
                           overrides=None):
    """Evaluate all enabled Phase 16 entry vetoes for one candidate entry.

    ``research_context`` is the per-symbol Phase 15 context mapping (e.g.
    ``{"funding_rate": 0.0001, "liquidations": {...}}``); missing fields are
    ignored (fail-open).  Returns ``(allowed, reason)``.
    """
    cfg = resolve_filter_config(overrides=overrides, settings_obj=settings_obj)
    if not cfg["enabled"] or side not in (1, -1):
        return True, ""
    ctx = research_context if isinstance(research_context, dict) else {}

    if cfg["funding_enabled"]:
        rate = _extract_rate(ctx.get("funding_rate"))
        blocked, reason = funding_veto(side, rate,
                                       long_min=cfg["funding_long_min"],
                                       short_max=cfg["funding_short_max"])
        if blocked:
            return False, f"{symbol}: {reason}"

    if cfg["liquidation_enabled"]:
        blocked, reason = liquidation_veto(
            side, ctx.get("liquidations"),
            cascade_usd=cfg["liquidation_cascade_usd"])
        if blocked:
            return False, f"{symbol}: {reason}"

    return True, ""


def funding_blocked_indices(signals, funding_aligned, cfg):
    """Return bar positions where a new entry is vetoed by funding alignment.

    ``signals`` is a pandas Series (or array) of -1/0/1 and ``funding_aligned``
    is the causal funding-rate Series already forward-filled to the same grid.
    Rows with non-finite funding are allowed (fail-open).  Used by the
    walk-forward backtest so live and historical entry rules match exactly.
    """
    if not cfg or not cfg.get("enabled") or not cfg.get("funding_enabled"):
        return set()
    sig = np.asarray(signals, dtype=float)
    rates = np.asarray(funding_aligned, dtype=float)
    if len(sig) != len(rates):
        raise ValueError("signals and funding_aligned must be aligned")
    blocked = set()
    long_min = float(cfg.get("funding_long_min", DEFAULT_FUNDING_LONG_MIN))
    short_max = float(cfg.get("funding_short_max", DEFAULT_FUNDING_SHORT_MAX))
    for i in range(len(sig)):
        s = sig[i]
        if not np.isfinite(s) or s == 0:
            continue
        rate = rates[i]
        if not np.isfinite(rate):
            continue
        side = 1 if s > 0 else -1
        if side == 1 and rate < long_min:
            blocked.add(i)
        elif side == -1 and rate > short_max:
            blocked.add(i)
    return blocked
