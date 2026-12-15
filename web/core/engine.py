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
            "close": None,
            "open": None,
            "high": None,
            "low": None,
            "rsi_5m": None,
            "ema20_5m": None,
            "ema_dist_pct": None,     # (close / ema20 - 1) * 100
            "signal": 0,              # 0 none, 1 long, -1 short
            "signal_reason": "",
            "updated": None,
        }

    def refresh(self):
        """Fetch 5M klines every tick; recompute the locked daily regime
        from CLOSED 1D candles at most once per hour.

        A daily-refresh failure keeps the last good locked regime (if any) and
        does not prevent the 5M scan from refreshing.
        """
        now = time.time()
        for sym in self.symbols:
            if now - self._last_daily_fetch[sym] >= DAILY_REFRESH_SECONDS:
                try:
                    self._refresh_daily(sym)
                    self._last_daily_fetch[sym] = now
                except Exception as e:
                    self.state[sym]["updated"] = time.time()
                    print(f"[engine] daily refresh failed {sym}: {type(e).__name__} {str(e)[:120]}")
            try:
                self._refresh_5m(sym)
            except Exception as e:
                self.state[sym]["updated"] = time.time()
                print(f"[engine] 5m refresh failed {sym}: {type(e).__name__} {str(e)[:120]}")

    def _refresh_daily(self, sym):
        """Compute the regime from the last 20 CLOSED 1D candles only.

        The most recent (still forming) 1D candle is EXCLUDED so the daily
        trend never jiggles with live 5-second ticks.
        """
        bsym = BINANCE_SYMBOLS[sym]
        daily = fetch_klines(bsym, "1d", 50)
        closed = daily.iloc[:-1]                # drop the unclosed forming candle
        if len(closed) < DAILY_EMA_PERIOD:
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
        """Recompute 5M indicators and the trade signal using the LOCKED regime."""
        bsym = BINANCE_SYMBOLS[sym]
        m5 = fetch_klines(bsym, "5m", 200)
        daily = self._daily_cache[sym] or {}
        regime = self.current_regimes.get(sym)

        close_5 = m5["close"]
        rsi14 = rsi(close_5, RSI_PERIOD).iloc[-1]
        ema20_5 = ema(close_5, EXEC_EMA).iloc[-1]
        last_c = float(close_5.iloc[-1])
        open_c = float(m5["open"].iloc[-1])
        low = float(m5["low"].iloc[-1])
        high = float(m5["high"].iloc[-1])

        # vol-conditioned RSI triggers (Phase 14.2)
        rsi_long = daily.get("exec_rsi_long", EXEC_RSI_LONG)
        rsi_short = daily.get("exec_rsi_short", EXEC_RSI_SHORT)

        # triggers - Phase 11 logic, but the regime is LOCKED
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
            "close": last_c,
            "open": open_c,
            "high": high,
            "low": low,
            "rsi_5m": float(rsi14),
            "ema20_5m": float(ema20_5),
            "ema_dist_pct": (last_c / float(ema20_5) - 1.0) * 100.0 if ema20_5 else 0.0,
            "signal": int(signal),
            "signal_reason": reason,
            "updated": time.time(),
        }

    def latest_candles(self, sym, interval="5m", limit=250):
        """Fetch klines for the self-hosted chart history endpoint."""
        return fetch_klines(BINANCE_SYMBOLS[sym], interval, limit)
