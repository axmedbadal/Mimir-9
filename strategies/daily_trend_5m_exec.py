"""MIMIR-9 Phase 11: The Institutional Execution Model - HYPOTHESIS GENERATOR.

Separates ALPHA (Daily) from EXECUTION (5M). This is how real money is managed:
the slow chart tells us WHERE to be (direction), the fast chart tells us WHEN to
enter (timing).

STEP 1 - THE DAILY SIGNAL (alpha):
  * Daily EMA(20) and Daily ATR(14) computed on the 1D frame and forward-filled
    down to the 5M grid (f_macro_ema20 / f_macro_atr14 / f_daily_regime).
  * BULLISH REGIME : Daily close > Daily EMA(20)  -> LONG-only hunting ground.
  * BEARISH REGIME : Daily close < Daily EMA(20)  -> SHORT-only hunting ground.

STEP 2 - THE 5M TRIGGER (execution):
  * 5M RSI(14) and 5M EMA(20) on the execution chart.
  * LONG  : Daily regime bullish AND 5M RSI < 35 (short-term pullback in an
            uptrend) AND price touches/pierces the 5M EMA(20).
  * SHORT : Daily regime bearish AND 5M RSI > 65 AND price touches 5M EMA(20).

STEP 3 - RISK & EXIT (daily scale, engine-managed via exit_cfg):
  * SL        : 1.5 x DAILY ATR (NOT 5M ATR - give the daily trend room).
  * Trailing  : 2 x DAILY ATR from the highest high / lowest low after entry.
  * Time stop : None - hold as long as the Daily regime is intact.
"""

import numpy as np
import pandas as pd

from config import settings
from features.indicators import ema, rsi


def generate_signals(df_features, regime_series=None):
    """Daily-regime + 5M-pullback signal frame. df_features must contain OHLCV plus
    the daily alpha columns f_macro_ema20 / f_macro_atr14 / f_daily_regime
    (ffill'd down to the 5M grid by the feature matrix).
    Returns DataFrame with columns: signal, regime (+ helper columns)."""
    close = df_features["close"]
    high = df_features["high"]
    low = df_features["low"]

    # 5M execution indicators (causal)
    rsi14 = rsi(close, settings.RSI_PERIOD)
    ema20_5m = ema(close, settings.EXEC_EMA)

    # Daily regime (ffill'd from the 1D frame) - already on the 5M grid
    d_regime = df_features.get("f_daily_regime", 0.5)

    # ---- Volatility-conditioned execution thresholds (Phase 14.2) ----
    # Causal, matching strategies.execution_rules.high_vol_thresholds and the
    # live engine/paper trader: daily ATR% is compared with its rolling
    # ATR_HIGHVOL_LOOKBACK-day quantile computed on ONE observation per UTC day
    # (closed daily candles, expanded back down to the 5M grid). When daily vol
    # is in the top quintile, demand a deeper pullback (RSI 30/70 instead of
    # 35/65) and use a wider 2.0x DailyATR stop.
    daily_atr_pct = (df_features["f_macro_atr14"] / df_features["f_macro_close"].replace(0, np.nan))
    day_key = daily_atr_pct.index.floor("D")
    daily_obs = daily_atr_pct.groupby(day_key).first()
    atr_pct_hist = daily_obs.rolling(
        settings.ATR_HIGHVOL_LOOKBACK,
        min_periods=settings.ATR_HIGHVOL_LOOKBACK,
    ).quantile(settings.ATR_HIGHVOL_QUANTILE)
    day_hv = (daily_obs >= atr_pct_hist).fillna(False).astype(float)
    high_vol_mode = pd.Series(day_key.map(day_hv).astype(float), index=df_features.index).fillna(0.0)
    df_features["f_high_vol_mode"] = high_vol_mode
    df_features["f_sl_atr_mult"] = np.where(
        high_vol_mode > 0.5, settings.EXEC_SL_DAILY_ATR_HIGHVOL, settings.PAPER_SL_DAILY_ATR)

    rsi_long = np.where(high_vol_mode > 0.5, settings.EXEC_RSI_LONG_HIGHVOL, settings.EXEC_RSI_LONG)
    rsi_short = np.where(high_vol_mode > 0.5, settings.EXEC_RSI_SHORT_HIGHVOL, settings.EXEC_RSI_SHORT)

    # LONG: bullish regime + RSI pulled back below threshold + price touched/pierced EMA20
    long_ok = (d_regime > 0.5) & (rsi14 < rsi_long) & (low <= ema20_5m)
    # SHORT: bearish regime + RSI spiked above threshold + price touched 5M EMA20
    short_ok = (d_regime < 0.5) & (rsi14 > rsi_short) & (high >= ema20_5m)

    signal = pd.Series(0, index=df_features.index, dtype=int)
    signal[short_ok] = -1
    signal[long_ok] = 1

    # ---- Council features (added to df_features so they reach MarketState) ----
    # Agent1: how far price is from the Daily EMA in Daily ATR units
    df_features["f_daily_dist_atr"] = df_features.get(
        "f_daily_dist_atr", (close - df_features.get("f_macro_ema20", close)) /
        df_features.get("f_macro_atr14", 1e-9).replace(0, np.nan))
    # Agent2: RSI pullback quality - did RSI actually CROSS 35/65 recently?
    cross_low = (rsi14 < settings.EXEC_RSI_LONG) & (rsi14.shift(1) >= settings.EXEC_RSI_LONG)
    cross_high = (rsi14 > settings.EXEC_RSI_SHORT) & (rsi14.shift(1) <= settings.EXEC_RSI_SHORT)
    df_features["f_rsi_cross_low"] = cross_low.rolling(3, min_periods=1).max().fillna(0)
    df_features["f_rsi_cross_high"] = cross_high.rolling(3, min_periods=1).max().fillna(0)

    out = pd.DataFrame(index=df_features.index)
    out["signal"] = signal
    if regime_series is not None:
        out["regime"] = regime_series.reindex(df_features.index).fillna("LOW_VOL")
    else:
        out["regime"] = pd.Series("LOW_VOL", index=df_features.index)
    out["rsi14"] = rsi14
    out["ema20"] = ema20_5m
    return out


if __name__ == "__main__":
    from data.fetcher import load_multi_timeframe
    from features.regime import RegimeModel
    from features.microstructure import compute_feature_matrix
    d = load_multi_timeframe(settings.SYMBOLS[0])
    hmm = RegimeModel(); reg = hmm.fit_predict(d["df"])
    fmat = compute_feature_matrix(d["df"], d["macro"], hmm=hmm, hmm_regime=reg)
    sig = generate_signals(fmat, regime_series=reg["regime"])
    print("Signal distribution:", sig["signal"].value_counts().to_dict())
    print("Daily regime split:", fmat["f_daily_regime"].value_counts().to_dict())
