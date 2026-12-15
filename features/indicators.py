"""MIMIR-9: Pure indicator math (numpy/pandas). Strictly causal - every value at [i]
uses ONLY data up to [i] via rolling/shift semantics. No look-ahead bias."""

import numpy as np
import pandas as pd


def ema(series, span):
    return series.ewm(span=span, adjust=False).mean()


def sma(series, window):
    return series.rolling(window).mean()


def rsi(series, period=14):
    delta = series.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / period, adjust=False).mean()
    avg_loss = loss.ewm(alpha=1.0 / period, adjust=False).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    values = 100.0 - (100.0 / (1.0 + rs))
    values = values.mask((avg_loss == 0.0) & (avg_gain > 0.0), 100.0)
    return values.fillna(50.0)


def true_range(df):
    prev_close = df["close"].shift(1)
    tr = pd.concat([
        df["high"] - df["low"],
        (df["high"] - prev_close).abs(),
        (df["low"] - prev_close).abs(),
    ], axis=1).max(axis=1)
    return tr


def atr(df, period=14):
    return true_range(df).ewm(alpha=1.0 / period, adjust=False).mean()


def bollinger(df, period=20, num_std=2.0):
    mid = sma(df["close"], period)
    std = df["close"].rolling(period).std(ddof=0)
    return mid, mid + num_std * std, mid - num_std * std


def zscore(series, window=20):
    mean = series.rolling(window).mean()
    std = series.rolling(window).std(ddof=0)
    return (series - mean) / std.replace(0.0, np.nan)


def chandelier_exit(df, period=22, mult=3.0):
    """Chandelier Exit: highest high - mult*ATR (long) and lowest low + mult*ATR (short)."""
    atr_ = atr(df, period)
    hh = df["high"].rolling(period).max()
    ll = df["low"].rolling(period).min()
    return hh - mult * atr_, ll + mult * atr_


def cumulative_volume_delta(df, window=50):
    """Volume delta proxy: (Close-Open) signed flow scaled by volume. Causal (rolling sum)."""
    signed = np.sign(df["close"] - df["open"]).where(df["close"] != df["open"], 0)
    delta = signed * df["volume"]
    return delta.rolling(window).sum()


def max_drawdown_series(equity):
    if not isinstance(equity, pd.Series):
        equity = pd.Series(equity)
    running_max = equity.cummax()
    return (equity - running_max) / running_max


def half_life_ou(series, min_len=40):
    """OLS estimate of Ornstein-Uhlenbeck mean reversion half-life. Accepts Series or ndarray."""
    if isinstance(series, pd.Series):
        y = series.values
    else:
        y = np.asarray(series, dtype=float)
    if len(y) < min_len:
        return np.nan
    y_lag = y[:-1]
    delta_y = np.diff(y)
    mask = ~(np.isnan(y_lag) | np.isnan(delta_y)) & (np.isfinite(y_lag)) & (np.isfinite(delta_y))
    if mask.sum() < min_len - 10:
        return np.nan
    X = np.c_[np.ones(mask.sum()), y_lag[mask]]
    beta = np.linalg.lstsq(X, delta_y[mask], rcond=None)[0]
    lam = beta[1]
    if lam >= 0 or not np.isfinite(lam):
        return np.inf
    return -np.log(2.0) / lam
