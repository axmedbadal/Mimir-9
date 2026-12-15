"""MIMIR-9 Phase 11: shared execution-rule helpers.

These pure functions are the single source of truth for the daily-regime and
5M-pullback trigger logic.  The backtest signal generator, the live web engine
and the standalone paper trader all use the same touch semantics (a wick to the
5M EMA counts) and the same RSI thresholds.
"""

import numpy as np
import pandas as pd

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
