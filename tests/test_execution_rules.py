"""Tests for shared execution rules and vectorized backtest parity."""

import numpy as np
import pandas as pd
import pytest

from config import settings
from strategies.execution_rules import (
    BULL, BEAR, daily_regime, high_vol_thresholds, execution_signal,
)
from strategies.daily_trend_5m_exec import generate_signals


def test_daily_regime():
    assert daily_regime(101.0, 100.0) == BULL
    assert daily_regime(99.0, 100.0) == BEAR
    assert daily_regime(100.0, 100.0) == BEAR  # strict > for BULL


def test_high_vol_thresholds():
    hist = list(range(1, 21))  # last=20 is the max -> top quintile
    hv, rl, rs, sl = high_vol_thresholds(
        hist, 20, 0.80,
        rsi_long_base=35, rsi_short_base=65, sl_mult_base=1.5,
        rsi_long_highvol=30, rsi_short_highvol=70, sl_mult_highvol=2.0)
    assert hv is True
    assert (rl, rs, sl) == (30, 70, 2.0)

    # low-vol: history rises to 100 then falls to 50 (well below 80th percentile)
    hist_low = list(range(50, 70)) + [50]
    hv, rl, rs, sl = high_vol_thresholds(
        hist_low, 20, 0.80,
        rsi_long_base=35, rsi_short_base=65, sl_mult_base=1.5,
        rsi_long_highvol=30, rsi_short_highvol=70, sl_mult_highvol=2.0)
    assert hv is False
    assert (rl, rs, sl) == (35, 65, 1.5)

    # insufficient history -> defaults, never high-vol
    hv, rl, rs, sl = high_vol_thresholds([1, 2, 3], 20, 0.80)
    assert hv is False
    assert (rl, rs, sl) == (35, 65, 1.5)


def test_execution_signal_touch_and_thresholds():
    # Long: wick touches EMA20 even though close is above it
    sig, reason = execution_signal(BULL, 34.9, 99.5, 101.0, 100.0)
    assert sig == 1 and "BULL" in reason
    # RSI must be strictly below threshold
    assert execution_signal(BULL, 35.0, 99.0, 101.0, 100.0)[0] == 0
    # No touch (low above EMA20) -> no signal
    assert execution_signal(BULL, 30.0, 100.5, 101.0, 100.0)[0] == 0
    # High-vol thresholds are passed through
    assert execution_signal(BULL, 32.0, 99.0, 101.0, 100.0, rsi_long=30)[0] == 0

    # Short: wick touches EMA20 from above
    sig, reason = execution_signal(BEAR, 65.1, 99.0, 100.5, 100.0)
    assert sig == -1 and "BEAR" in reason
    assert execution_signal(BEAR, 65.0, 99.0, 100.5, 100.0)[0] == 0
    assert execution_signal(BEAR, 70.0, 99.0, 99.5, 100.0)[0] == 0


def test_execution_helpers_stop_target_trail_and_correlation():
    from strategies.execution_rules import (
        initial_stop, scale_out_target, update_extreme, effective_stop,
        stop_breached, target_reached, aligned_correlation,
    )
    assert initial_stop(100.0, 1, 2.0, 1.5) == pytest.approx(97.0)
    assert initial_stop(100.0, -1, 2.0, 1.5) == pytest.approx(103.0)
    assert scale_out_target(100.0, 1, 2.0, 1.5) == pytest.approx(103.0)
    assert scale_out_target(100.0, -1, 2.0, 1.5) == pytest.approx(97.0)

    ext = update_extreme(1, 100.0, 104.0)
    assert ext == 104.0 and update_extreme(1, ext, 103.0) == 104.0
    ext_s = update_extreme(-1, 100.0, 96.0)
    assert ext_s == 96.0 and update_extreme(-1, ext_s, 99.0) == 96.0

    # Not activated below 2x ATR favorable excursion -> initial stop.
    assert effective_stop(1, 100.0, 97.0, 103.0, 2.0,
                          trail_atr=2.0, activate_atr=2.0) == pytest.approx(97.0)
    # Activated: trail 2x ATR behind the extreme, floored at breakeven after partial.
    assert effective_stop(1, 100.0, 97.0, 106.0, 2.0,
                          partial_taken=True, trail_atr=2.0,
                          activate_atr=2.0) == pytest.approx(102.0)
    assert effective_stop(-1, 100.0, 103.0, 94.0, 2.0,
                          partial_taken=True, trail_atr=2.0,
                          activate_atr=2.0) == pytest.approx(98.0)
    assert stop_breached(1, 96.0, 101.0, 97.0) is True
    assert stop_breached(1, 98.0, 101.0, 97.0) is False
    assert stop_breached(-1, 99.0, 104.0, 103.0) is True
    assert target_reached(1, 99.0, 104.0, 103.0) is True
    assert target_reached(-1, 96.0, 101.0, 97.0) is True

    idx = pd.date_range("2026-01-01", periods=12, freq="5min", tz="UTC")
    a = pd.Series(list(range(12)), index=idx, dtype=float)
    assert aligned_correlation(a, a) == pytest.approx(1.0)
    assert aligned_correlation(a.iloc[:9], a.iloc[:9]) is None
    assert aligned_correlation(a, pd.Series(dtype=float)) is None


def _synthetic_features(days=25, bars_per_day=288):
    rng = np.random.RandomState(7)
    n = days * bars_per_day
    idx = pd.date_range("2024-01-01", periods=n, freq="5min", tz="UTC")
    ret = rng.normal(0, 0.002, n)
    close = 100.0 * np.exp(np.cumsum(ret))
    high = close * (1.0 + np.abs(rng.normal(0, 0.001, n)))
    low = close * (1.0 - np.abs(rng.normal(0, 0.001, n)))
    open_ = close * (1.0 + rng.normal(0, 0.0005, n))
    df = pd.DataFrame({
        "open": open_, "high": high, "low": low, "close": close,
        "volume": np.full(n, 1000.0),
    }, index=idx)
    day_idx = pd.Series(idx, index=idx).dt.floor("D").values
    # Stepwise daily macro columns: constant within each UTC day
    macro_close = pd.Series(close, index=idx).groupby(day_idx).transform("first")
    macro_atr = pd.Series(1.0, index=idx)
    # flip daily regime by alternating days (constant within day)
    day_num = pd.Series(idx, index=idx).dt.dayofyear.values
    regime = (day_num % 2 == 0).astype(float)
    df["f_macro_close"] = macro_close
    df["f_macro_atr14"] = macro_atr
    df["f_daily_regime"] = regime
    return df


def test_generate_signals_matches_shared_execution_rules():
    df = _synthetic_features()
    out = generate_signals(df)   # generate_signals adds f_* columns in place
    assert set(out["signal"].unique()).issubset({-1, 0, 1})
    assert set(df["f_sl_atr_mult"].dropna().unique()).issubset(
        {settings.PAPER_SL_DAILY_ATR, settings.EXEC_SL_DAILY_ATR_HIGHVOL})

    hv = df["f_high_vol_mode"].fillna(0.0).values
    regime = df["f_daily_regime"].values
    rsi14 = out["rsi14"].values
    ema20 = out["ema20"].values
    low = df["low"].values
    high = df["high"].values
    expected = []
    for i in range(len(df)):
        reg = BULL if regime[i] > 0.5 else BEAR
        rl = settings.EXEC_RSI_LONG_HIGHVOL if hv[i] > 0.5 else settings.EXEC_RSI_LONG
        rs = settings.EXEC_RSI_SHORT_HIGHVOL if hv[i] > 0.5 else settings.EXEC_RSI_SHORT
        sig, _ = execution_signal(reg, rsi14[i], low[i], high[i], ema20[i],
                                  rsi_long=rl, rsi_short=rs)
        expected.append(sig)
    assert out["signal"].values.tolist() == expected
