"""MIMIR-9 Phase 14.1: Locked Daily Regime (public Binance data, no keys).

Ports the EXACT Phase 11 logic from strategies/daily_trend_5m_exec.py onto
PUBLIC Binance REST klines:
  * Daily regime : Last CLOSED daily close > EMA(20) = BULL, else BEAR
                   (1D klines, EXCLUDING the unclosed forming candle)
  * 5M trigger   : RSI(14) < 35 AND Close <= EMA(20) in BULL regime  (5M klines)
                   RSI(14) > 65 AND Close >= EMA(20) in BEAR regime
  * Risk         : SL = Entry -/+ (1.5 x Daily ATR); exit on regime flip

The Daily regime is LOCKED: it is recomputed at most once per hour from CLOSED
1D candles only, so a live 5-second price wiggle can never flip BULL/BEAR back
and forth (the "ghost candle" whipsaw bug).

No API keys required - all data comes from https://api.binance.com/api/v3/klines
"""

import os
import sys
import time

import numpy as np
import pandas as pd
import requests

# Allow running/importing this module from any working directory.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from config import settings as cfg
from features.indicators import ema, rsi, atr, true_range  # re-exported for callers
from strategies.execution_rules import (
    BULL, BEAR, execution_signal, high_vol_thresholds,
)

BINANCE_BASE = "https://api.binance.com/api/v3/klines"
SYMBOLS = ["SOL", "XRP", "ADA", "XLM"]
BINANCE_SYMBOLS = {s: f"{s}USDT" for s in SYMBOLS}

# Single source of truth is config.settings; these names are kept for callers
# that imported them from this module in earlier phases.
DAILY_EMA_PERIOD = cfg.DAILY_EMA
DAILY_ATR_PERIOD = cfg.DAILY_ATR_PERIOD
RSI_PERIOD = cfg.RSI_PERIOD
EXEC_EMA = cfg.EXEC_EMA
EXEC_RSI_LONG = cfg.EXEC_RSI_LONG
EXEC_RSI_SHORT = cfg.EXEC_RSI_SHORT
SL_DAILY_ATR = cfg.EXEC_SL_DAILY_ATR

# volatility-conditioned execution thresholds (Phase 14.2)
ATR_HIGHVOL_LOOKBACK = getattr(cfg, "ATR_HIGHVOL_LOOKBACK", 20)
ATR_HIGHVOL_QUANTILE = getattr(cfg, "ATR_HIGHVOL_QUANTILE", 0.80)
EXEC_RSI_LONG_HIGHVOL = getattr(cfg, "EXEC_RSI_LONG_HIGHVOL", 30)
EXEC_RSI_SHORT_HIGHVOL = getattr(cfg, "EXEC_RSI_SHORT_HIGHVOL", 70)
SL_DAILY_ATR_HIGHVOL = getattr(cfg, "EXEC_SL_DAILY_ATR_HIGHVOL", 2.0)

# The locked daily regime is recomputed at most once per hour (Phase 14.1).
DAILY_REFRESH_SECONDS = getattr(cfg, "REGIME_LOCK_SECONDS", 3600)
MARKET_DATA_STALE_SECONDS = float(getattr(cfg, "MARKET_DATA_STALE_SECONDS", 60))
MARKET_DATA_MAX_BAR_AGE_SECONDS = float(getattr(cfg, "MARKET_DATA_MAX_BAR_AGE_SECONDS", 900))

_INTERVAL_MS = {
    "1m": 60_000, "3m": 180_000, "5m": 300_000, "15m": 900_000,
    "30m": 1_800_000, "1h": 3_600_000, "4h": 14_400_000,
    "1d": 86_400_000,
}


def interval_ms(interval):
    """Duration of a supported kline interval in milliseconds."""
    try:
        return _INTERVAL_MS[str(interval)]
    except KeyError:
        raise ValueError(f"unsupported interval: {interval}")


def closed_bars_only(df, interval, now_ms=None):
    """Return only bars whose close time is at or before ``now_ms``.

    Binance kline endpoints include the currently forming candle as the last
    row.  Strategy indicators and signals must never consume that row.
    """
    if df is None or len(df) == 0:
        return df
    now_ms = int(time.time() * 1000) if now_ms is None else int(now_ms)
    cutoff = now_ms - interval_ms(interval)
    ts = df["ts"].astype(float)
    return df[ts <= cutoff].copy()


def fetch_klines(symbol, interval, limit):
    """Fetch PUBLIC klines. Returns DataFrame with open/high/low/close/volume + ts (ms)."""
    r = requests.get(BINANCE_BASE, params={
        "symbol": symbol, "interval": interval, "limit": limit}, timeout=15)
    r.raise_for_status()
    rows = r.json()
    df = pd.DataFrame(rows, columns=[
        "ts", "open", "high", "low", "close", "volume",
        "close_time", "qav", "trades", "tbb", "tbq", "ignore"])
    df = df[["ts", "open", "high", "low", "close", "volume"]].astype(float)
    return df


class MarketEngine:
    """Holds per-symbol state: regime, daily EMA/ATR, 5M RSI/EMA, last price.

    The daily regime is LOCKED in memory (``current_regimes``) and only
    recomputed from CLOSED 1D candles at most once per hour, so intra-hour
    price wiggles can never make BULL/BEAR flip back and forth.
    """

    def __init__(self, symbols=None):
        self.symbols = symbols or SYMBOLS
        self.state = {s: self._blank(s) for s in self.symbols}
        self.current_regimes = {s: None for s in self.symbols}
        self._daily_cache = {s: None for s in self.symbols}   # closed-candle data
        self._last_daily_fetch = {s: 0.0 for s in self.symbols}
        self._daily_stale = {s: True for s in self.symbols}

    @staticmethod
    def _blank(sym):
        return {
            "symbol": sym,
            "regime": None,           # BULL / BEAR
            "daily_close": None,
            "daily_ema20": None,
            "daily_atr14": None,
            "daily_dist_atr": None,   # (close - ema20) / atr14
            "high_vol": False,        # daily ATR% in top 20% of rolling 20-day range
            "sl_atr_mult": SL_DAILY_ATR,
            "exec_rsi_long": EXEC_RSI_LONG,
            "exec_rsi_short": EXEC_RSI_SHORT,
            "close": None,            # latest live price (forming candle close)
            "current_price": None,    # tick-based exits use this only
            "open": None,             # last CLOSED 5m bar OHLC (signal input only)
            "high": None,
            "low": None,
            "bar_close": None,
            "bar_open_time": None,    # epoch seconds; immutable per closed bar
            "bar_close_time": None,
            "rsi_5m": None,
            "ema20_5m": None,
            "ema_dist_pct": None,     # (close / ema20 - 1) * 100
            "signal": 0,              # 0 none, 1 long, -1 short
            "signal_reason": "",
            "stale": True,
            "daily_stale": True,
            "stale_reason": "no market data",
            "last_market_data_at": None,
            "updated": None,
        }

    def is_market_data_stale(self, sym, now=None):
        """True unless a fresh closed-bar snapshot was refreshed recently."""
        st = self.state.get(sym) or {}
        if (st.get("stale") or st.get("daily_stale")
                or st.get("last_market_data_at") is None):
            return True
        now = time.time() if now is None else float(now)
        return (now - float(st["last_market_data_at"])) > MARKET_DATA_STALE_SECONDS

    def _mark_market_stale(self, sym, reason):
        """Mark a failed 5M refresh stale without touching updated/timestamps."""
        st = self.state.get(sym)
        if not st:
            return
        st["stale"] = True
        st["stale_reason"] = reason
        st["signal"] = 0
        st["signal_reason"] = reason

    def refresh(self):
        """Fetch CLOSED 5M bars every tick; recompute the locked daily regime
        from CLOSED 1D candles at most once per hour.

        Failures never advance ``updated`` or ``last_market_data_at``: they set
        explicit stale state and zero the signal so new entries are blocked.
        """
        now = time.time()
        for sym in self.symbols:
            if now - self._last_daily_fetch[sym] >= DAILY_REFRESH_SECONDS:
                try:
                    self._refresh_daily(sym)
                    self._last_daily_fetch[sym] = now
                    self._daily_stale[sym] = False
                except Exception as e:
                    self._daily_stale[sym] = True
                    self.state[sym]["daily_stale"] = True
                    self.state[sym]["signal"] = 0
                    self.state[sym]["signal_reason"] = "daily data stale"
                    print(f"[engine] daily refresh failed {sym}: {type(e).__name__} {str(e)[:120]}")
            try:
                self._refresh_5m(sym)
            except Exception as e:
                reason = f"5m refresh failed: {type(e).__name__}"
                self._mark_market_stale(sym, reason)
                print(f"[engine] 5m refresh failed {sym}: {type(e).__name__} {str(e)[:120]}")

    def _refresh_daily(self, sym):
        """Compute the regime from CLOSED 1D candles only.

        Bars whose close time is still in the future (the forming candle) are
        EXCLUDED so the daily trend never jiggles with live 5-second ticks.
        """
        bsym = BINANCE_SYMBOLS[sym]
        daily = fetch_klines(bsym, "1d", 51)
        closed = closed_bars_only(daily, "1d")
        if closed is None or len(closed) < DAILY_EMA_PERIOD:
            raise RuntimeError("not enough closed daily candles")
        close_d = closed["close"]
        ema20_d = ema(close_d, DAILY_EMA_PERIOD).iloc[-1]
        atr14_d = atr(closed, DAILY_ATR_PERIOD).iloc[-1]
        if not np.isfinite(atr14_d) or atr14_d <= 0:
            raise RuntimeError("invalid Daily ATR")
        last_d = close_d.iloc[-1]               # last CLOSED daily close
        regime = BULL if last_d > ema20_d else BEAR
        dist_atr = (last_d - ema20_d) / atr14_d if atr14_d and np.isfinite(atr14_d) else 0.0

        # ---- vol-conditioned mode (Phase 14.2, causal) ----
        # daily ATR% vs the rolling 20-day 80th percentile of CLOSED candles only.
        atr_pct = (atr(closed, DAILY_ATR_PERIOD) / close_d.replace(0, np.nan)).dropna()
        high_vol, exec_rsi_long, exec_rsi_short, sl_atr_mult = high_vol_thresholds(
            atr_pct,
            ATR_HIGHVOL_LOOKBACK, ATR_HIGHVOL_QUANTILE,
            rsi_long_base=EXEC_RSI_LONG, rsi_short_base=EXEC_RSI_SHORT,
            sl_mult_base=SL_DAILY_ATR,
            rsi_long_highvol=EXEC_RSI_LONG_HIGHVOL,
            rsi_short_highvol=EXEC_RSI_SHORT_HIGHVOL,
            sl_mult_highvol=SL_DAILY_ATR_HIGHVOL,
        )

        self._daily_cache[sym] = {
            "daily_close": float(last_d),
            "daily_ema20": float(ema20_d),
            "daily_atr14": float(atr14_d),
            "daily_dist_atr": float(dist_atr),
            "high_vol": high_vol,
            "sl_atr_mult": float(sl_atr_mult),
            "exec_rsi_long": int(exec_rsi_long),
            "exec_rsi_short": int(exec_rsi_short),
        }
        self.current_regimes[sym] = regime

    def _refresh_5m(self, sym):
        """Recompute 5M indicators/signals on CLOSED bars only.

        The last closed 5m bar gets an immutable ``bar_open_time``; the latest
        (still forming) candle contributes only ``current_price`` for tick-based
        risk exits, never strategy indicator/signal inputs or bar high/low hits.
        """
        bsym = BINANCE_SYMBOLS[sym]
        raw = fetch_klines(bsym, "5m", 201)
        now = time.time()
        now_ms = int(now * 1000)
        m5 = closed_bars_only(raw, "5m", now_ms)
        if m5 is None or len(m5) < max(RSI_PERIOD, EXEC_EMA) + 2:
            raise RuntimeError("not enough closed 5m candles")
        last_bar = m5.iloc[-1]
        last_open_ms = int(float(last_bar["ts"]))
        last_close_ms = last_open_ms + interval_ms("5m")
        if (now_ms - last_close_ms) / 1000.0 > MARKET_DATA_MAX_BAR_AGE_SECONDS:
            raise RuntimeError("stale closed 5m bar")
        if raw is None or len(raw) == 0:
            raise RuntimeError("missing live price")
        current_price = float(raw["close"].iloc[-1])
        if not np.isfinite(current_price) or current_price <= 0:
            raise RuntimeError("invalid live price")

        daily = self._daily_cache[sym] or {}
        regime = self.current_regimes.get(sym)
        daily_stale = bool(self._daily_stale.get(sym, True))

        close_5 = m5["close"]
        rsi14 = rsi(close_5, RSI_PERIOD).iloc[-1]
        ema20_5 = ema(close_5, EXEC_EMA).iloc[-1]
        bar_close = float(last_bar["close"])
        open_c = float(last_bar["open"])
        low = float(last_bar["low"])
        high = float(last_bar["high"])

        # vol-conditioned RSI triggers (Phase 14.2)
        rsi_long = daily.get("exec_rsi_long", EXEC_RSI_LONG)
        rsi_short = daily.get("exec_rsi_short", EXEC_RSI_SHORT)

        # triggers - Phase 11 logic, but the regime is LOCKED and bars are CLOSED
        if daily_stale or regime not in (BULL, BEAR):
            signal, reason = 0, ("daily data stale" if daily_stale
                                 else "daily regime unavailable")
        else:
            signal, reason = execution_signal(
                regime, float(rsi14), low, high, float(ema20_5),
                rsi_long=rsi_long, rsi_short=rsi_short,
            )

        self.state[sym] = {
            "symbol": sym,
            "regime": regime,
            "daily_close": daily.get("daily_close"),
            "daily_ema20": daily.get("daily_ema20"),
            "daily_atr14": daily.get("daily_atr14"),
            "daily_dist_atr": daily.get("daily_dist_atr"),
            "high_vol": daily.get("high_vol", False),
            "sl_atr_mult": daily.get("sl_atr_mult", SL_DAILY_ATR),
            "exec_rsi_long": daily.get("exec_rsi_long", EXEC_RSI_LONG),
            "exec_rsi_short": daily.get("exec_rsi_short", EXEC_RSI_SHORT),
            "close": current_price,
            "current_price": current_price,
            "open": open_c,
            "high": high,
            "low": low,
            "bar_close": bar_close,
            "bar_open_time": last_open_ms // 1000,
            "bar_close_time": last_close_ms // 1000,
            "rsi_5m": float(rsi14),
            "ema20_5m": float(ema20_5),
            "ema_dist_pct": (bar_close / float(ema20_5) - 1.0) * 100.0 if ema20_5 else 0.0,
            "signal": int(signal),
            "signal_reason": reason,
            "stale": False,
            "daily_stale": daily_stale,
            "stale_reason": "daily data stale" if daily_stale else None,
            "last_market_data_at": now,
            "updated": now,
        }

    def latest_candles(self, sym, interval="5m", limit=250):
        """Fetch klines for the self-hosted chart history endpoint."""
        return fetch_klines(BINANCE_SYMBOLS[sym], interval, limit)
