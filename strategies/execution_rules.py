"""MIMIR-9 Phase 11: shared execution-rule helpers.

These pure functions are the single source of truth for the daily-regime and
5M-pullback trigger logic.  The backtest signal generator, the live web engine
and the standalone paper trader all use the same touch semantics (a wick to the
5M EMA counts) and the same RSI thresholds.
"""

import numpy as np
import pandas as pd

from config import settings

BULL = "BULL"
BEAR = "BEAR"


def daily_regime(last_closed_close, daily_ema20):
    """BULL when the last CLOSED daily close is above its EMA(20), else BEAR."""
    return BULL if float(last_closed_close) > float(daily_ema20) else BEAR


def high_vol_thresholds(atr_pct_history, lookback, quantile,
                        rsi_long_base=35, rsi_short_base=65,
                        sl_mult_base=1.5, rsi_long_highvol=30,
                        rsi_short_highvol=70, sl_mult_highvol=2.0):
    """Return (high_vol, rsi_long, rsi_short, sl_mult) from a daily ATR% series.

    ``atr_pct_history`` must contain only CLOSED daily observations and be in
    chronological order.  The comparison is against the rolling ``lookback``
    quantile of that same series (the historical distribution up to that date).
    """
    s = pd.Series(atr_pct_history, dtype=float).dropna()
    if len(s) == 0:
        return False, rsi_long_base, rsi_short_base, sl_mult_base
    hist = s.rolling(lookback, min_periods=lookback).quantile(quantile)
    last_hist = hist.iloc[-1]
    high_vol = bool(np.isfinite(last_hist) and s.iloc[-1] >= last_hist)
    if high_vol:
        return True, rsi_long_highvol, rsi_short_highvol, sl_mult_highvol
    return False, rsi_long_base, rsi_short_base, sl_mult_base


def execution_signal(regime, rsi_value, low, high, ema20, rsi_long=35, rsi_short=65):
    """Evaluate the Phase 11 execution trigger for one 5M bar.

    LONG  : BULL regime, RSI < rsi_long and the bar's low touched/pierced EMA20.
    SHORT : BEAR regime, RSI > rsi_short and the bar's high touched/pierced EMA20.

    Returns ``(signal, reason)`` where signal is +1, -1 or 0.
    """
    if regime == BULL and rsi_value < rsi_long and low <= ema20:
        return 1, f"BULL + RSI<{rsi_long:g} + touched EMA20"
    if regime == BEAR and rsi_value > rsi_short and high >= ema20:
        return -1, f"BEAR + RSI>{rsi_short:g} + touched EMA20"
    return 0, ""


def _finite_positive(value):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return None
    return v if np.isfinite(v) and v > 0.0 else None


def initial_stop(entry, side, atr, sl_mult):
    """Initial hard stop: entry -/+ sl_mult x ATR (long / short)."""
    side = int(side)
    if side not in (1, -1):
        raise ValueError("side must be 1 or -1")
    entry = float(entry)
    atr = _finite_positive(atr)
    sl_mult = _finite_positive(sl_mult)
    if atr is None or sl_mult is None:
        raise ValueError("atr and sl_mult must be positive and finite")
    return entry - side * sl_mult * atr


def scale_out_target(entry, side, atr, sl_mult):
    """First scale-out target: entry +/- sl_mult x ATR (same band as SL)."""
    side = int(side)
    if side not in (1, -1):
        raise ValueError("side must be 1 or -1")
    entry = float(entry)
    atr = _finite_positive(atr)
    sl_mult = _finite_positive(sl_mult)
    if atr is None or sl_mult is None:
        raise ValueError("atr and sl_mult must be positive and finite")
    return entry + side * sl_mult * atr


def update_extreme(side, extreme, price):
    """Update the post-entry favorable extreme with one observation."""
    side = int(side)
    price = float(price)
    if extreme is None:
        return price
    extreme = float(extreme)
    return max(extreme, price) if side == 1 else min(extreme, price)


def trail_activated(side, entry, extreme, atr, activate_atr=None):
    """True once favorable excursion reaches activate_atr x ATR."""
    side = int(side)
    atr = _finite_positive(atr)
    if atr is None or extreme is None:
        return False
    if activate_atr is None:
        activate_atr = getattr(settings, "EXEC_TRAIL_ACTIVATE_ATR", 2.0)
    activate_atr = _finite_positive(activate_atr)
    if activate_atr is None:
        return False
    excursion = (float(extreme) - float(entry)) * side
    return excursion >= activate_atr * atr


def effective_stop(side, entry, initial_stop_price, extreme, atr,
                   partial_taken=False, trail_atr=None, activate_atr=None):
    """Stop for the remaining position given the post-entry favorable extreme.

    * floor = initial hard stop before the partial, breakeven after it.
    * Runner trail = extreme -/+ trail_atr x ATR, enabled after
      activate_atr x ATR favorable excursion.
    * The stop is never worse than the floor (initial risk / breakeven).
    """
    side = int(side)
    if side not in (1, -1):
        raise ValueError("side must be 1 or -1")
    entry = float(entry)
    floor = entry if partial_taken else float(initial_stop_price)
    atr = _finite_positive(atr)
    if atr is None or extreme is None:
        return floor
    if trail_atr is None:
        trail_atr = getattr(settings, "EXEC_TRAIL_DAILY_ATR", 2.0)
    trail_atr = _finite_positive(trail_atr)
    if trail_atr is None:
        return floor
    if not trail_activated(side, entry, extreme, atr, activate_atr):
        return floor
    trail = float(extreme) - side * trail_atr * atr
    return max(floor, trail) if side == 1 else min(floor, trail)


def stop_breached(side, low, high, stop):
    """True if a bar/tick range touches the stop (long low <= stop, short high >= stop)."""
    side = int(side)
    stop = float(stop)
    if side == 1:
        return float(low) <= stop
    if side == -1:
        return float(high) >= stop
    raise ValueError("side must be 1 or -1")


def target_reached(side, low, high, target):
    """True if a bar/tick range touches the target (long high >= target, short low <= target)."""
    side = int(side)
    target = float(target)
    if side == 1:
        return float(high) >= target
    if side == -1:
        return float(low) <= target
    raise ValueError("side must be 1 or -1")


def aligned_correlation(a, b, min_overlap=10):
    """Timestamp-aligned Pearson correlation of two return Series.

    Returns None when either input is missing, overlap < min_overlap, or the
    correlation is non-finite.
    """
    if a is None or b is None:
        return None
    joined = pd.concat(
        [a.rename("a"), b.rename("b")], axis=1, join="inner").dropna()
    if len(joined) < min_overlap:
        return None
    c = float(joined["a"].corr(joined["b"]))
    return c if np.isfinite(c) else None
