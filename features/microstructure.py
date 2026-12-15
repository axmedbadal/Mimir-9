"""MIMIR-9: THE WELL - advanced multi-feature market microstructure matrix.

Produces a pandas DataFrame with 30+ features per primary candle. Every computation is
STRICTLY causal (rolling/expanding windows reference only past data). Multi-timeframe
(macro) alignment uses only concurrent/past macro info reshaped down to the primary grid.
"""

import numpy as np
import pandas as pd

from config import settings
from features.indicators import (
    ema, sma, rsi, atr, bollinger, zscore,
    cumulative_volume_delta, true_range,
)
from features.regime import RegimeModel, _build_regime_obs

MACRO_EMA_FAST = settings.MACRO_EMA_FAST
MACRO_EMA_SLOW = settings.MACRO_EMA_SLOW


def _resample_macro(df):
    """Resample raw primary data up to MACRO_TIMEFRAME in a strictly causal way.

    OHLCV bars from Binance/ccxt are stamped with their OPEN time.  Aggregating
    into a macro bucket with ``label="left", closed="left"`` keeps that stamp,
    then shifting the index forward by one macro period moves it to the time the
    bucket's close is actually known.  Without this shift a 5M bar inside day D
    would see day D's final close (a one-day look-ahead).
    """
    out = df.resample(settings.MACRO_TIMEFRAME, label="left", closed="left").agg({
        "open": "first", "high": "max", "low": "min",
        "close": "last", "volume": "sum",
    }).dropna()
    out.index = out.index + pd.tseries.frequencies.to_offset(settings.MACRO_TIMEFRAME)
    return out


def _shift_macro_down(macro_series, index_primary):
    """Map completed macro values down to the primary grid via forward-fill.

    ``macro_series`` is already stamped at the time its bucket CLOSED, so a
    primary bar at time t only ever sees macro data that was known at t.
    """
    return macro_series.reindex(index_primary, method="ffill")


def compute_feature_matrix(primary_df, macro_df,
                           funding=None, open_interest=None,
                           hmm=None, hmm_regime=None):
    """Build the full feature matrix.

    ``hmm`` / ``hmm_regime`` are accepted only for API compatibility with legacy
    research/demo code and are deliberately IGNORED: the HMM-derived features
    (f_regime_highvol, f_regime_highvol_proba, f_dyn_z_thresh) were removed from the
    active pipeline because they were NaN-degenerate in walk-forward test windows.
    """
    df = primary_df.copy()
    close = df["close"]

    # ---- base returns ----
    df["f_ret"] = close.pct_change()
    log_close = np.log(close)
    df["f_logret"] = log_close.diff().replace([np.inf, -np.inf], np.nan)

    # ---- momentum ----
    df["f_rsi_14"] = rsi(close, 14)
    for p in (7, 21, 50):
        df[f"f_mom_{p}"] = close.pct_change(p)

    # ---- Bollinger / Z-score ----
    bb_mid, bb_up, bb_lo = bollinger(df, settings.BB_PERIOD, settings.BB_STD)
    df["f_bb_mid"] = bb_mid
    df["f_bb_up"] = bb_up
    df["f_bb_lo"] = bb_lo
    df["f_bb_width"] = (bb_up - bb_lo) / bb_mid.replace(0, np.nan)
    df["f_bb_pctb"] = (close - bb_lo) / (bb_up - bb_lo).replace(0, np.nan)
    df["f_zscore"] = zscore(close, settings.BB_PERIOD)

    # ---- volatility ----
    df["f_atr"] = atr(df, settings.ATR_PERIOD)
    df["f_atr_pct"] = df["f_atr"] / close * 100.0
    tr = true_range(df)
    df["f_tr_pct"] = tr / close * 100.0
    df["f_vol_10"] = df["f_logret"].rolling(10).std(ddof=0)
    df["f_vol_30"] = df["f_logret"].rolling(30).std(ddof=0)
    df["f_vol_ratio"] = df["f_vol_10"] / df["f_vol_30"].replace(0, np.nan)

    # ---- EMAs ----
    for sp in settings.EMA_IE:
        df[f"f_ema_{sp}"] = ema(close, sp)
    df["f_ema_gap_50_200"] = (ema(close, 50) / ema(close, 200) - 1.0)
    df["f_ema_gap_8_21"] = (ema(close, 8) / ema(close, 21) - 1.0)
    df["f_price_vs_ema50"] = close / ema(close, 50) - 1.0

    # ---- MACD ----
    macd = ema(close, 12) - ema(close, 26)
    macd_sig = macd.ewm(span=9, adjust=False).mean()
    df["f_macd"] = macd
    df["f_macd_sig"] = macd_sig
    df["f_macd_hist"] = macd - macd_sig

    # ---- Order-flow proxy: volume delta ----
    signed = np.sign(close - df["open"]).where(close != df["open"], 0)
    df["f_vol_delta"] = signed * df["volume"]
    df["f_cum_vol_delta"] = df["f_vol_delta"].cumsum()
    df["f_vol_delta_20"] = df["f_vol_delta"].rolling(20).sum()
    df["f_vol_delta_ratio"] = df["f_vol_delta_20"] / df["f_vol_delta"].abs().rolling(20).sum().replace(0, np.nan)

    # ---- Liquidity proxy: rolling std of volume (dry liquidity = sharp moves) ----
    df["f_liq_std_20"] = df["volume"].rolling(20).std(ddof=0)
    df["f_liq_std_ratio"] = df["volume"].rolling(20).std(ddof=0) / df["volume"].rolling(20).mean().replace(0, np.nan)
    df["f_vol_z"] = zscore(df["volume"], 30)
    df["f_vol_ma"] = sma(df["volume"], 20)

    # ---- Multi-timeframe macro trend alignment ----
    if macro_df is not None and len(macro_df):
        macro_resampled = _resample_macro(macro_df)
        macro_close = macro_resampled["close"]
        me50 = ema(macro_close, MACRO_EMA_FAST)
        me200 = ema(macro_close, MACRO_EMA_SLOW)
        macro_trend = (me50 > me200).astype(float)
        macro_gap = (me50 / me200 - 1.0)
        # map completed macro values (stamped at bucket close) down to the primary grid
        df["f_macro_ema50"] = _shift_macro_down(me50, df.index)
        df["f_macro_ema200"] = _shift_macro_down(me200, df.index)
        df["f_macro_trend"] = _shift_macro_down(macro_trend, df.index)
        df["f_macro_gap"] = _shift_macro_down(macro_gap, df.index)
        df["f_macro_trend_prev"] = df["f_macro_trend"].shift(1)
        df["f_macro_trend_change"] = (df["f_macro_trend"] - df["f_macro_trend_prev"]).fillna(0)

        # Phase 11 daily alpha frame (MACRO_TIMEFRAME = 1d): EMA(20) regime,
        # ATR(14) risk, distance-from-EMA and ATR-expansion for the Council.
        me20 = ema(macro_close, settings.DAILY_EMA)
        matr14 = atr(macro_resampled, settings.DAILY_ATR_PERIOD)
        matr_ma = matr14.rolling(20).mean().replace(0, np.nan)
        df["f_macro_close"] = _shift_macro_down(macro_close, df.index)
        df["f_macro_ema20"] = _shift_macro_down(me20, df.index)
        df["f_macro_atr14"] = _shift_macro_down(matr14, df.index)
        df["f_macro_atr_ratio"] = _shift_macro_down(matr14 / matr_ma, df.index)
        df["f_daily_regime"] = _shift_macro_down(
            (macro_close > me20).astype(float), df.index)
        df["f_daily_dist_atr"] = _shift_macro_down(
            (macro_close - me20) / matr14.replace(0, np.nan), df.index)

    # ---- Funding / open interest (if provided, reindexed causally) ----
    if funding is not None and len(funding):
        fr = funding.reindex(df.index, method="ffill")["fundingRate"]
        df["f_funding"] = fr
        df["f_funding_ma_3"] = fr.rolling(3).mean()
        df["f_funding_cum"] = fr.cumsum()
    if open_interest is not None and len(open_interest):
        oi = open_interest.reindex(df.index, method="ffill")["openInterestValue"]
        oo = oi.astype(float)
        df["f_oi"] = oo
        df["f_oi_chg"] = oo.diff()
        df["f_oi_z"] = zscore(oo, 20)

    # ---- exhaustion / label target (for ML): forward realized return (UNSHIFTED label) ----
    # NOTE: label uses close[i+1]/close[i] -1, i.e. next candle return relative to features at i.
    # Features at index i are causal; the label is what we predict. True next-bar return.
    df["f_fwd_ret"] = close.pct_change(1).shift(-1)

    feature_cols = [c for c in df.columns if c.startswith("f_")]
    df.dropna(how="all", subset=feature_cols, inplace=True)
    return df


def feature_columns(df):
    return [c for c in df.columns if c.startswith("f_") and c not in ("f_fwd_ret",)]


if __name__ == "__main__":
    from data.fetcher import load_multi_timeframe
    from config import settings as s
    console = __import__("rich.console", fromlist=["Console"]).Console()
    sym = s.SYMBOLS[0]
    d = load_multi_timeframe(sym)
    hmm = RegimeModel()
    reg = hmm.fit_predict(d["df"])
    df = compute_feature_matrix(d["df"], d["macro"], hmm=hmm, hmm_regime=reg)
    feats = feature_columns(df)
    console.print(f"[bold green]{len(feats)} feature columns[/] for {sym}")
    print(feats)
    console.print(f"\nRegimes: {reg['regime'].value_counts().to_dict()}")
    print(df.tail(3).round(4)[feats[:10]])