"""MIMIR-9 Phase 12: Live Paper Deployment (No Council).

The raw Phase 11 strategy (Daily Regime + 5M Pullback) is the final strategy.
This module runs it LIVE against Binance USDT-M TESTNET futures:

  * every 4 hours  : fetch 1D candles -> Daily EMA(20) / ATR(14) -> regime per alt
  * every 5 seconds: fetch 5M candles -> 5M RSI(14) / EMA(20) -> trigger check
  * LONG  : Bullish regime AND RSI<35 AND low<=EMA(20)   -> market LONG
  * SHORT : Bearish regime AND RSI>65 AND high>=EMA(20)  -> market SHORT
  * sizing: 10 USDT notional per trade
  * SL    : stop-loss order at Entry -/+ (sl_mult x Daily ATR)
  * exits : at entry +/- (sl_mult x Daily ATR) bank 50% and move SL to
            breakeven; the runner trails 2x Daily ATR behind the post-entry
            extreme once 2x Daily ATR in favor (never worse than the initial
            stop / breakeven). A Daily regime flip closes the remainder.
  * live  : tick exits evaluate ONLY the fresh current_price (never a closed
            bar's wick); stale data blocks triggers and exit management.
  * costs : taker fee per side + adverse slippage in SIM fills
  * limits: MAX_CONCURRENT_POSITIONS, side-aware 5m log-return correlation
            veto (fetch failures fail closed), 1h REGIME FLIP cooldown
  * safety: circuit breaker if paper daily P&L < -$50 (flattens open
            positions and blocks new entries); missing/invalid Daily ATR
            rejects the entry (never a fabricated fallback).

The trigger / high-vol threshold rules are shared with the backtest and web
engine via ``strategies.execution_rules``.

Modes:
  * TESTNET  : BINANCE_TESTNET_API_KEY/SECRET set -> real testnet orders via ccxt
  * SIM      : no keys -> local fills (same logic, no network orders)

Run standalone:   python paper_trader.py
"""
import sys, os, time, argparse
from datetime import datetime, timezone
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import ccxt
from rich.console import Console

from config import settings
from features.indicators import ema, atr, rsi
from intelligence.research_context import fetch_funding_context
from risk.research_filters import evaluate_entry_filters
from strategies.execution_rules import (
    BULL, BEAR, daily_regime, high_vol_thresholds, execution_signal,
    initial_stop as calc_initial_stop, scale_out_target, effective_stop,
    stop_breached, target_reached, update_extreme, aligned_correlation,
)

console = Console()


def _fut_symbol(sym):
    """'SOL/USDT' -> 'SOL/USDT:USDT' (USDT-M futures symbol)."""
    base, quote = sym.split("/")
    return f"{base}/{quote}:{quote}"


def _build_testnet_exchange(api_key, secret):
    ex = ccxt.binanceusdm({
        "apiKey": api_key,
        "secret": secret,
        "enableRateLimit": True,
        "options": {
            "defaultType": "future",
            "fetchCurrencies": False,   # testnet has no sapi; skip currency load
            "adjustForTimeDifference": True,
        },
    })
    ex.has["fetchCurrencies"] = False
    base = settings.BINANCE_TESTNET_URL.rstrip("/").replace("/fapi/v1", "")
    ex.urls["api"]["fapiPublic"] = base + "/fapi/v1"
    ex.urls["api"]["fapiPublicV2"] = base + "/fapi/v1"
    ex.urls["api"]["fapiPrivate"] = base + "/fapi/v1"
    ex.urls["api"]["fapiPrivateV2"] = base + "/fapi/v1"
    ex.urls["api"]["fapiData"] = base + "/fapi/v1"
    return ex


def _candles(ex, symbol, timeframe, limit):
    """Fetch OHLCV via ccxt and return a clean DataFrame indexed by UTC dt."""
    rows = ex.fetch_ohlcv(symbol, timeframe, limit=limit)
    if not rows:
        raise RuntimeError(f"No OHLCV for {symbol} {timeframe}")
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["open", "high", "low", "close"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.drop_duplicates(subset="ts").set_index("ts").sort_index()
    if df[(df[["open", "high", "low", "close"]] <= 0).any(axis=1)].shape[0]:
        raise RuntimeError(f"Invalid price rows for {symbol} {timeframe}")
    return df


class PaperTrader:
    def __init__(self, symbols=None, position_usd=None):
        self.symbols = symbols or settings.SYMBOLS
        self.position_usd = position_usd or settings.PAPER_POSITION_USD
        if not np.isfinite(self.position_usd) or self.position_usd <= 0:
            raise ValueError("PAPER_POSITION_USD must be positive and finite")
        self.api_key = settings.BINANCE_TESTNET_API_KEY
        self.secret = settings.BINANCE_TESTNET_SECRET
        if bool(self.api_key) != bool(self.secret):
            raise ValueError("Both BINANCE_TESTNET_API_KEY and SECRET must be set, or neither")
        self.live = bool(self.api_key and self.secret)

        # testnet futures exchange (orders + testnet candles) OR live spot (data only)
        if self.live:
            self.ex = _build_testnet_exchange(self.api_key, self.secret)
            self.order_symbol = {s: _fut_symbol(s) for s in self.symbols}
            self.data_symbol = self.order_symbol
        else:
            from data.fetcher import _new_exchange
            self.ex = _new_exchange()
            self.order_symbol = {}
            self.data_symbol = {s: s for s in self.symbols}
            console.print("[yellow]No BINANCE_TESTNET_API_KEY/SECRET -> SIM MODE (local fills, no orders).[/]")

        self.regimes = {}          # symbol -> "BULL"/"BEAR"
        self.daily_atr = {}        # symbol -> Daily ATR(14)
        self.daily_ema = {}        # symbol -> Daily EMA(20)
        self.positions = {}        # symbol -> dict(entry, qty, side, sl, daily_atr, ts, order_id, sl_order_id)
        self.scan = {}             # symbol -> dict(open, high, low, close, rsi, ema20, ema_dist_pct)
        self.alerts = []           # rolling alert log (newest last)
        self._daily_stale = {}     # symbol -> True when the latest refresh failed
        self._scan_stale = {s: True for s in self.symbols}
        self._last_market_data_at = {s: None for s in self.symbols}
        self._entry_bars = {}      # sym -> set((bar_open_time, side))
        self._flip_cooldown = {}   # sym -> timestamp of last REGIME FLIP exit
        self._sl_mult = {s: settings.PAPER_SL_DAILY_ATR for s in self.symbols}
        self._rsi_long = {s: settings.EXEC_RSI_LONG for s in self.symbols}
        self._rsi_short = {s: settings.EXEC_RSI_SHORT for s in self.symbols}
        self.session = {
            "day": datetime.now(timezone.utc).date().isoformat(),
            "start_equity": settings.PAPER_START_BALANCE,
            "day_start_equity": settings.PAPER_START_BALANCE,
            "equity": settings.PAPER_START_BALANCE,
            "pnl_today": 0.0,
            "trades_taken": 0,
            "wins": 0,
            "losses": 0,
            "halted": False,
        }
        self.halted = False
        self.status = "STARTING"
        self._last_daily_refresh = 0.0
        self._realized = 0.0
        # Phase 16 (config-gated): latest public research context + log throttle
        self._research_ctx = {}
        self._last_research_refresh = 0.0
        self._filter_log = {}

    # --------------------------------------------------------------- helpers
    def _refresh_research_context(self):
        """Refresh public funding context for the Phase 16 entry guard."""
        if not getattr(settings, "PHASE16_ENABLED", False):
            return
        now = time.time()
        refresh = float(getattr(settings, "RESEARCH_CONTEXT_REFRESH_SECONDS", 300))
        if now - self._last_research_refresh < refresh:
            return
        self._last_research_refresh = now
        timeout = float(getattr(settings, "RESEARCH_CONTEXT_TIMEOUT_SECONDS", 8.0))
        for sym in self.symbols:
            try:
                ctx = fetch_funding_context(sym, timeout=timeout)
            except Exception:
                ctx = {}
            if ctx:
                self._research_ctx[sym] = ctx
    def _market_is_stale(self, sym, now=None):
        if self._scan_stale.get(sym, True):
            return True
        ts = self._last_market_data_at.get(sym)
        if ts is None:
            return True
        now = time.time() if now is None else float(now)
        max_age = float(getattr(settings, "MARKET_DATA_STALE_SECONDS", 60))
        return (now - float(ts)) > max_age

    def _claim_entry_bar(self, sym, side, bar_open_time):
        """One entry attempt per (symbol, closed 5m bar, direction)."""
        if side not in (1, -1) or bar_open_time is None:
            return False
        try:
            key = (int(bar_open_time), int(side))
        except (TypeError, ValueError):
            return False
        seen = self._entry_bars.setdefault(sym, set())
        if key in seen:
            return False
        seen.add(key)
        if len(seen) > 64:
            self._entry_bars[sym] = set(sorted(seen)[-32:])
        return True

    def _now(self):
        return datetime.now().strftime("%H:%M:%S")

    def _log(self, msg):
        line = f"[{self._now()}] {msg}"
        self.alerts.append(line)
        self.alerts = self.alerts[-50:]
        console.print(line)

    def _mark_equity(self, prices):
        today = datetime.now(timezone.utc).date().isoformat()
        if self.session["day"] != today:
            self.session["day"] = today
            self.session["day_start_equity"] = self.session["equity"]
            self.session["pnl_today"] = 0.0
            if self.halted:
                self.halted = False
                self.status = "SCANNING"
                self._log("new UTC day - daily circuit breaker reset")
        eq = self.session["start_equity"] + self._realized
        for sym, pos in self.positions.items():
            px = prices.get(sym, pos["entry"])
            qty = float(pos.get("remaining_qty") if pos.get("remaining_qty") is not None else pos["qty"])
            upnl = (px - pos["entry"]) * qty * pos["side"]
            eq += upnl
        self.session["equity"] = eq
        self.session["pnl_today"] = eq - self.session["day_start_equity"]

    def _in_flip_cooldown(self, sym):
        """True if a REGIME FLIP closed this symbol within the cooldown (1h)."""
        ts = self._flip_cooldown.get(sym)
        if ts is None:
            return False
        cooldown = float(getattr(settings, "REGIME_FLIP_COOLDOWN", 3600.0))
        return (time.time() - ts) < cooldown

    def _fetch_log_returns(self, sym, window=None):
        """Closed 5m log-returns for correlation veto (network I/O)."""
        window = int(window or getattr(settings, "CORR_RETURN_WINDOW", 20))
        raw = _candles(self.ex, self.data_symbol[sym], "5m", limit=window + 6)
        if raw is None or len(raw) < 2:
            return None
        cutoff = pd.Timestamp(time.time(), unit="s", tz="UTC") - pd.Timedelta(minutes=5)
        closed = raw[raw.index <= cutoff]
        if closed is None or len(closed) < 2:
            return None
        close = pd.to_numeric(closed["close"], errors="coerce").astype(float)
        ret = (np.log(close.where(close > 0))
               .replace([np.inf, -np.inf], np.nan).dropna().tail(window))
        return ret

    def _correlation_veto(self, sym, side):
        """Side-aware same-direction correlation veto vs open positions.

        Fetches closed 5m returns for the candidate and every open symbol.
        Fetch errors fail CLOSED (entry blocked); opposite-side aligned
        exposure is a partial hedge and is allowed.
        """
        others = {o: int(p["side"]) for o, p in self.positions.items() if o != sym}
        if not others:
            return False
        returns = {}
        try:
            for k in ({sym} | set(others)):
                returns[k] = self._fetch_log_returns(k)
        except Exception as e:
            self._log(f"correlation veto check failed {sym}: {type(e).__name__} "
                      f"{str(e)[:100]} - entry blocked")
            return True
        threshold = float(getattr(settings, "CORRELATION_VETO_THRESHOLD", 0.7))
        for other, other_side in others.items():
            c = aligned_correlation(returns.get(sym), returns.get(other))
            if c is not None and c * side * other_side > threshold:
                return True
        return False

    def _circuit_breaker(self):
        if not self.halted and self.session["pnl_today"] <= settings.PAPER_CIRCUIT_BREAKER_USD:
            self.halted = True
            self.status = "HALTED"
            self._log("CIRCUIT BREAKER TRIGGERED (paper daily P&L below -$50) - flattening positions")
            for sym in list(self.positions.keys()):
                self._close(sym, "circuit_breaker")
            self.session["equity"] = self.session["start_equity"] + self._realized
            self.session["pnl_today"] = self.session["equity"] - self.session["day_start_equity"]

    # ------------------------------------------------------- daily regime (4h)
    def refresh_daily(self):
        self._log("Refreshing Daily EMA(20)/ATR(14) regimes...")
        refreshed = False
        for sym in self.symbols:
            try:
                raw_daily = _candles(self.ex, self.data_symbol[sym], "1d", limit=61)
                cutoff = pd.Timestamp(time.time(), unit="s", tz="UTC") - pd.Timedelta(days=1)
                closed = raw_daily[raw_daily.index <= cutoff]
                if len(closed) < settings.DAILY_EMA:
                    raise RuntimeError("not enough closed daily candles")
                close = closed["close"]
                ema20 = ema(close, settings.DAILY_EMA).iloc[-1]
                atr14 = atr(closed, settings.DAILY_ATR_PERIOD).iloc[-1]
                if not np.isfinite(atr14) or atr14 <= 0:
                    raise RuntimeError("invalid Daily ATR")
                regime = daily_regime(close.iloc[-1], ema20)
                atr_pct = (atr(closed, settings.DAILY_ATR_PERIOD) / close.replace(0, np.nan)).dropna()
                high_vol, rsi_long, rsi_short, sl_mult = high_vol_thresholds(
                    atr_pct,
                    settings.ATR_HIGHVOL_LOOKBACK, settings.ATR_HIGHVOL_QUANTILE,
                    rsi_long_base=settings.EXEC_RSI_LONG,
                    rsi_short_base=settings.EXEC_RSI_SHORT,
                    sl_mult_base=settings.PAPER_SL_DAILY_ATR,
                    rsi_long_highvol=settings.EXEC_RSI_LONG_HIGHVOL,
                    rsi_short_highvol=settings.EXEC_RSI_SHORT_HIGHVOL,
                    sl_mult_highvol=settings.EXEC_SL_DAILY_ATR_HIGHVOL,
                )
                self.regimes[sym] = regime
                self.daily_atr[sym] = float(atr14)
                self.daily_ema[sym] = float(ema20)
                self._sl_mult[sym] = sl_mult
                self._rsi_long[sym] = rsi_long
                self._rsi_short[sym] = rsi_short
                self._daily_stale[sym] = False
                refreshed = True
                self._log(f"{sym.split('/')[0]} regime={regime} close={close.iloc[-1]:.4f} "
                          f"EMA20={ema20:.4f} DailyATR={atr14:.4f}")
            except Exception as e:
                # Keep the last good regime/ATR but block new entries for this symbol
                # until a refresh succeeds; exits keep working on the stale values.
                self._daily_stale[sym] = True
                self._log(f"daily refresh failed {sym}: {type(e).__name__} {str(e)[:120]}")
        if refreshed:
            self._last_daily_refresh = time.time()

    # ------------------------------------------------------------ 5M scanner
    def scan_5m(self, sym):
        """Scan CLOSED 5m bars only; expose forming close as current_price."""
        raw = _candles(self.ex, self.data_symbol[sym], "5m", limit=101)
        now = time.time()
        cutoff = pd.Timestamp(now, unit="s", tz="UTC") - pd.Timedelta(minutes=5)
        closed = raw[raw.index <= cutoff]
        if len(closed) < max(settings.RSI_PERIOD, settings.EXEC_EMA) + 2:
            raise RuntimeError("not enough closed 5m candles")
        last = closed.iloc[-1]
        last_open_ms = int(closed.index[-1].timestamp() * 1000)
        last_close_ms = last_open_ms + 300_000
        max_age = float(getattr(settings, "MARKET_DATA_MAX_BAR_AGE_SECONDS", 900))
        if (now * 1000 - last_close_ms) / 1000.0 > max_age:
            raise RuntimeError("stale closed 5m bar")
        current_price = float(raw["close"].iloc[-1])
        if not np.isfinite(current_price) or current_price <= 0:
            raise RuntimeError("invalid live price")
        close = closed["close"]
        rsi14 = rsi(close, settings.RSI_PERIOD).iloc[-1]
        ema20_5m = ema(close, settings.EXEC_EMA).iloc[-1]
        bar_close = float(last["close"])
        self.scan[sym] = {
            "open": float(last["open"]),
            "high": float(last["high"]),
            "low": float(last["low"]),
            "close": bar_close,
            "current_price": current_price,
            "rsi": float(rsi14),
            "ema20": float(ema20_5m),
            "ema_dist_pct": (bar_close / float(ema20_5m) - 1.0) * 100.0 if ema20_5m else 0.0,
            "bar_open_time": int(closed.index[-1].timestamp()),
            "updated": now,
        }
        self._scan_stale[sym] = False
        self._last_market_data_at[sym] = now

    def _trigger(self, sym):
        s = self.scan.get(sym)
        regime = self.regimes.get(sym)
        if (not s or not regime or self._daily_stale.get(sym)
                or self._market_is_stale(sym)):
            return 0, ""
        rsi14 = s["rsi"]
        ema20_5m = s["ema20"]
        signal, _ = execution_signal(
            regime, rsi14, s["low"], s["high"], ema20_5m,
            rsi_long=self._rsi_long[sym], rsi_short=self._rsi_short[sym],
        )
        if signal == 1:
            return 1, (f"{sym.split('/')[0]} 5M RSI {rsi14:.1f} < {self._rsi_long[sym]}, "
                       f"low {s['low']:.4f} <= EMA20, BULL regime -> LONG")
        if signal == -1:
            return -1, (f"{sym.split('/')[0]} 5M RSI {rsi14:.1f} > {self._rsi_short[sym]}, "
                        f"high {s['high']:.4f} >= EMA20, BEAR regime -> SHORT")
        return 0, ""

    # ----------------------------------------------------------- live actions
    def _price_precision(self, futsym, price):
        """Round a price to the exchange's tick precision when available."""
        fn = getattr(self.ex, "price_to_precision", None)
        if callable(fn):
            try:
                return float(fn(futsym, float(price)))
            except Exception:
                pass
        return float(price)

    def _qty_precision(self, futsym, qty):
        """Round a quantity to the exchange's amount precision when available."""
        fn = getattr(self.ex, "amount_to_precision", None)
        if callable(fn):
            try:
                return float(fn(futsym, float(qty)))
            except Exception:
                pass
        return float(qty)

    def _sync_sl_order(self, sym, pos, force=False):
        """Replace the TESTNET STOP_MARKET order for the current stop/qty.

        Live-only; SIM returns immediately.  Cancel failures are logged and
        abort the replacement so duplicate reduce-only orders are not placed;
        placement failures clear sl_order_id so the next tick can retry.
        """
        if not self.live:
            return True
        futsym = self.order_symbol[sym]
        target_sl = self._price_precision(futsym, pos["sl"])
        if (not force and pos.get("sl_order_id")
                and pos.get("sl_order_price") is not None
                and abs(target_sl - float(pos["sl_order_price"])) < 1e-12):
            return True
        old_id = pos.get("sl_order_id")
        if old_id:
            try:
                self.ex.cancel_order(old_id, futsym)
                pos["sl_order_id"] = None
                pos["sl_order_price"] = None
            except Exception as e:
                self._log(f"SL cancel failed {sym}: {type(e).__name__} "
                          f"{str(e)[:100]} - keeping existing SL")
                return False
        qty = pos.get("remaining_qty")
        if qty is None:
            qty = pos["qty"]
        qty = self._qty_precision(futsym, float(qty))
        if not np.isfinite(qty) or qty <= 0:
            self._log(f"SL replace skipped {sym}: invalid quantity")
            return False
        try:
            sl_order = self.ex.create_order(
                futsym, "STOP_MARKET", pos["side"] == 1 and "sell" or "buy",
                qty, None, {"stopPrice": target_sl, "reduceOnly": True})
            pos["sl_order_id"] = sl_order.get("id") if isinstance(sl_order, dict) else None
            pos["sl_order_price"] = target_sl
            return True
        except Exception as e:
            self._log(f"SL replace failed {sym}: {type(e).__name__} "
                      f"{str(e)[:120]} - tracked stop kept, will retry")
            pos["sl_order_id"] = None
            pos["sl_order_price"] = None
            return False

    def _open(self, sym, side):
        if sym in self.positions or self.halted:
            return
        if self._in_flip_cooldown(sym):
            self._log(f"entry skipped {sym}: regime-flip cooldown active")
            return
        max_pos = int(getattr(settings, "MAX_CONCURRENT_POSITIONS", 2))
        if len(self.positions) >= max_pos:
            self._log(f"entry skipped {sym}: max concurrent positions ({max_pos})")
            return
        px_signal = self.scan.get(sym, {}).get("current_price")
        if px_signal is None or not np.isfinite(float(px_signal)) or float(px_signal) <= 0:
            self._log(f"entry skipped {sym}: no fresh current_price")
            return
        px_signal = float(px_signal)
        raw_atr = self.daily_atr.get(sym)
        try:
            daily_atr = float(raw_atr)
        except (TypeError, ValueError):
            daily_atr = None
        if daily_atr is None or not np.isfinite(daily_atr) or daily_atr <= 0:
            self._log(f"entry skipped {sym}: Daily ATR missing/invalid")
            return
        try:
            sl_mult = float(self._sl_mult.get(sym, settings.PAPER_SL_DAILY_ATR))
        except (TypeError, ValueError):
            sl_mult = None
        if sl_mult is None or not np.isfinite(sl_mult) or sl_mult <= 0:
            self._log(f"entry skipped {sym}: invalid SL multiplier")
            return
        if self.positions and self._correlation_veto(sym, side):
            self._log(f"entry skipped {sym}: correlation veto")
            return
        px = px_signal
        qty = self.position_usd / px
        order_id = sl_order_id = None
        sl_order_price = None

        if self.live:
            futsym = self.order_symbol[sym]
            try:
                qty = self._qty_precision(futsym, qty)
                if not np.isfinite(qty) or qty <= 0:
                    self._log(f"entry failed {sym}: invalid exchange quantity")
                    return
                order = self.ex.create_market_order(futsym, side == 1 and "buy" or "sell", qty)
                order_id = order.get("id")
                fill = order.get("average") or order.get("price")
                if fill is not None:
                    fill = float(fill)
                    if np.isfinite(fill) and fill > 0:
                        px = fill
            except Exception as e:
                self._log(f"entry failed {sym}: {type(e).__name__} {str(e)[:160]}")
                return
        else:
            px = px_signal * (1.0 + side * settings.PAPER_SLIPPAGE_RATE)
            qty = self.position_usd / px

        if not np.isfinite(px) or px <= 0 or not np.isfinite(qty) or qty <= 0:
            self._log(f"entry failed {sym}: invalid fill price/qty")
            return
        sl_price = calc_initial_stop(px, side, daily_atr, sl_mult)
        target = scale_out_target(px, side, daily_atr, sl_mult)
        sl_dist = abs(px - sl_price)

        if self.live:
            futsym = self.order_symbol[sym]
            sl_order_price = self._price_precision(futsym, sl_price)
            try:
                sl_order = self.ex.create_order(
                    futsym, "STOP_MARKET", side == 1 and "sell" or "buy", qty,
                    None, {"stopPrice": sl_order_price, "reduceOnly": True})
                sl_order_id = sl_order.get("id") if isinstance(sl_order, dict) else None
            except Exception as e:
                sl_order_price = None
                self._log(f"SL order failed {sym}: {type(e).__name__} {str(e)[:120]} "
                          f"- attempting emergency close")
                try:
                    self.ex.create_order(
                        futsym, "MARKET", side == 1 and "sell" or "buy", qty,
                        None, {"reduceOnly": True})
                except Exception as e2:
                    self._log(f"EMERGENCY CLOSE FAILED {sym}: {type(e2).__name__} "
                              f"{str(e2)[:120]} - tracking naked position without SL")
                else:
                    self._log(f"emergency close filled {sym}; entry rolled back, no position tracked")
                    return

        self.positions[sym] = {
            "side": side, "qty": qty, "entry": px, "sl": sl_price,
            "sl_mult": sl_mult, "daily_atr": daily_atr, "target": target,
            "extreme": px, "partial_taken": False, "partial_pnl": 0.0,
            "remaining_qty": qty, "size": self.position_usd, "status": "open",
            "entry_bar_open_time": self.scan.get(sym, {}).get("bar_open_time"),
            "ts": self._now(), "order_id": order_id, "sl_order_id": sl_order_id,
            "sl_order_price": sl_order_price,
        }
        self._log(f"{sym.split('/')[0]} {'LONG' if side == 1 else 'SHORT'} EXECUTED @ ${px:.4f} "
                  f"| qty {qty:.4f} | SL ${sl_price:.4f} ({(abs(sl_dist) / px) * 100:.1f}%)")

    def _close(self, sym, reason, fill_price=None):
        pos = self.positions.get(sym)
        if not pos:
            return
        src = self.scan.get(sym, {})
        if fill_price is not None:
            px = float(fill_price)
        else:
            live = src.get("current_price")
            if live is None or not np.isfinite(float(live)) or float(live) <= 0:
                self._log(f"close skipped {sym}: no fresh current_price")
                return
            px = float(live)
        qty = float(pos.get("remaining_qty") if pos.get("remaining_qty") is not None else pos["qty"])
        if self.live:
            futsym = self.order_symbol[sym]
            try:
                qty = self._qty_precision(futsym, qty)
                if not np.isfinite(qty) or qty <= 0:
                    self._log(f"close skipped {sym}: invalid quantity")
                    return
                order = self.ex.create_order(
                    futsym, "MARKET", pos["side"] == 1 and "sell" or "buy",
                    qty, None, {"reduceOnly": True})
                if isinstance(order, dict):
                    ofill = order.get("average") or order.get("price")
                    if ofill is not None:
                        ofill = float(ofill)
                        if np.isfinite(ofill) and ofill > 0:
                            px = ofill
            except Exception as e:
                self._log(f"close failed {sym}: {type(e).__name__} {str(e)[:120]} - position kept")
                return
            if pos.get("sl_order_id"):
                try:
                    self.ex.cancel_order(pos["sl_order_id"], futsym)
                except Exception as e:
                    self._log(f"SL cancel failed {sym}: {type(e).__name__} "
                              f"{str(e)[:100]} - position closed locally")
        else:
            px = px * (1.0 - pos["side"] * settings.PAPER_SLIPPAGE_RATE)

        self.positions.pop(sym, None)
        gross = (px - pos["entry"]) * qty * pos["side"]
        entry_fee = pos["entry"] * qty * settings.FEE_RATE
        exit_fee = px * qty * settings.FEE_RATE
        pnl = gross - entry_fee - exit_fee
        partial_pnl = float(pos.get("partial_pnl", 0.0) or 0.0)
        total_pnl = pnl + partial_pnl
        self._realized += pnl
        self.session["trades_taken"] += 1
        if total_pnl > 0:
            self.session["wins"] += 1
        else:
            self.session["losses"] += 1
        if reason == "regime_exit":
            self._flip_cooldown[sym] = time.time()
        self._log(f"CLOSE {sym.split('/')[0]} ({reason}) @ ${px:.4f} | "
                  f"P&L {total_pnl:+.2f} USDT")

    def _partial_close(self, sym, price):
        """Bank scale_out_fraction of the position and move SL to breakeven."""
        pos = self.positions.get(sym)
        if not pos or pos.get("partial_taken"):
            return None
        try:
            px = float(price)
        except (TypeError, ValueError):
            return None
        if not np.isfinite(px) or px <= 0:
            return None
        frac = float(getattr(settings, "EXEC_SCALE_OUT_FRACTION", 0.5))
        avail = float(pos.get("remaining_qty") if pos.get("remaining_qty") is not None else pos["qty"])
        part_qty = avail * frac
        if part_qty <= 0:
            return None
        exit_px = px
        if self.live:
            futsym = self.order_symbol[sym]
            try:
                ord_qty = self._qty_precision(futsym, part_qty)
                if not np.isfinite(ord_qty) or ord_qty <= 0:
                    self._log(f"partial close skipped {sym}: invalid quantity")
                    return None
                order = self.ex.create_order(
                    futsym, "MARKET", pos["side"] == 1 and "sell" or "buy",
                    ord_qty, None, {"reduceOnly": True})
                if isinstance(order, dict):
                    ofill = order.get("average") or order.get("price")
                    if ofill is not None:
                        ofill = float(ofill)
                        if np.isfinite(ofill) and ofill > 0:
                            exit_px = ofill
                part_qty = ord_qty
            except Exception as e:
                self._log(f"partial close failed {sym}: {type(e).__name__} "
                          f"{str(e)[:120]} - position kept")
                return None
        else:
            exit_px = px * (1.0 - pos["side"] * settings.PAPER_SLIPPAGE_RATE)

        gross = (exit_px - pos["entry"]) * part_qty * pos["side"]
        entry_fee = pos["entry"] * part_qty * settings.FEE_RATE
        exit_fee = exit_px * part_qty * settings.FEE_RATE
        pnl = gross - entry_fee - exit_fee
        pos["remaining_qty"] = max(0.0, avail - part_qty)
        if "size" in pos and pos["qty"]:
            pos["remaining_size"] = float(pos["size"]) * (pos["remaining_qty"] / float(pos["qty"]))
        pos["partial_taken"] = True
        pos["partial_pnl"] = pnl
        pos["status"] = "partial"
        pos["sl"] = pos["entry"]          # breakeven floor for the runner
        self._realized += pnl
        self._update_trailing(sym, px, sync_live=False)
        if self.live:
            self._sync_sl_order(sym, pos, force=True)
        self._log(f"PARTIAL {sym.split('/')[0]} 50% @ ${exit_px:.4f} | "
                  f"P&L {pnl:+.2f} USDT | SL -> ${pos['sl']:.4f}")
        return pnl

    def _update_trailing(self, sym, price, sync_live=True):
        """Update the runner's post-entry extreme and effective trailing stop.

        Uses the fresh ``price`` observation only and is called AFTER exit
        checks so the new stop applies from the next tick.  Never loosens stop.
        """
        pos = self.positions.get(sym)
        if not pos:
            return
        try:
            px = float(price)
            entry = float(pos["entry"])
            side = int(pos["side"])
            daily_atr = float(pos.get("daily_atr"))
            sl_mult = float(pos.get("sl_mult", settings.PAPER_SL_DAILY_ATR))
        except (TypeError, ValueError):
            return
        if (not np.isfinite(px) or px <= 0 or not np.isfinite(entry)
                or not np.isfinite(daily_atr) or daily_atr <= 0
                or not np.isfinite(sl_mult) or sl_mult <= 0):
            return
        prev = pos.get("extreme", entry)
        try:
            prev = float(prev)
        except (TypeError, ValueError):
            prev = entry
        extreme = update_extreme(side, prev, px)
        init_stop = calc_initial_stop(entry, side, daily_atr, sl_mult)
        partial_taken = bool(pos.get("partial_taken")) or pos.get("status") == "partial"
        new_sl = effective_stop(
            side, entry, init_stop, extreme, daily_atr,
            partial_taken=partial_taken,
            trail_atr=float(getattr(settings, "EXEC_TRAIL_DAILY_ATR", 2.0)),
            activate_atr=float(getattr(settings, "EXEC_TRAIL_ACTIVATE_ATR", 2.0)))
        old_sl = float(pos.get("sl", new_sl))
        new_sl = max(old_sl, new_sl) if side == 1 else min(old_sl, new_sl)
        pos["extreme"] = float(extreme)
        pos["sl"] = float(new_sl)
        if sync_live and self.live:
            # _sync_sl_order is a no-op when the live STOP_MARKET already
            # matches; calling it every tick also retries a previously failed
            # cancel/replace instead of waiting for the stop to move again.
            self._sync_sl_order(sym, pos)

    def _manage_position(self, sym):
        """Tick-based position management using the fresh current_price only.

        Order: 1) stop-first full close, 2) first-target partial scale-out with
        breakeven/trailing runner, 3) daily regime flip close, 4) update
        extreme/trailing stop for the NEXT tick.  Stale data skips everything.
        """
        pos = self.positions.get(sym)
        if not pos or self._market_is_stale(sym):
            return
        s = self.scan.get(sym)
        if not s:
            return
        px_raw = s.get("current_price")
        try:
            px = float(px_raw)
        except (TypeError, ValueError):
            return
        if not np.isfinite(px) or px <= 0:
            return
        side = int(pos["side"])

        # 1) stop loss first
        if stop_breached(side, px, px, pos["sl"]):
            self._close(sym, "stop_loss", px)
            return

        # 2) first target -> bank partial, runner trails from breakeven
        if not pos.get("partial_taken"):
            target = pos.get("target")
            if target is not None and target_reached(side, px, px, target):
                self._partial_close(sym, px)
                return

        # 3) daily regime flip closes the remainder
        if not self._daily_stale.get(sym):
            regime = self.regimes.get(sym)
            if regime and ((side == 1 and regime == BEAR)
                           or (side == -1 and regime == BULL)):
                self._close(sym, "regime_exit", px)
                return

        # 4) no exit this tick -> update extreme/stop for next tick
        self._update_trailing(sym, px)

    def _check_sl(self, sym):
        pos = self.positions.get(sym)
        s = self.scan.get(sym)
        if not pos or not s or self._market_is_stale(sym):
            return False
        px = s.get("current_price")
        if px is None:
            return False
        px = float(px)
        if not np.isfinite(px) or px <= 0:
            return False
        if stop_breached(int(pos["side"]), px, px, pos["sl"]):
            self._close(sym, "stop_loss", px)
            return True
        return False

    def _check_regime_flip(self, sym):
        pos = self.positions.get(sym)
        regime = self.regimes.get(sym)
        if not pos or not regime:
            return
        if pos["side"] == 1 and regime == BEAR:
            self._close(sym, "regime_exit")
        elif pos["side"] == -1 and regime == BULL:
            self._close(sym, "regime_exit")

    # ------------------------------------------------------------- main tick
    def tick(self):
        # 1) daily regime refresh every 4 hours
        if time.time() - self._last_daily_refresh >= settings.DAILY_REFRESH_SECONDS:
            self.refresh_daily()
        # 1b) Phase 16 public funding context (no-op while disabled)
        self._refresh_research_context()
        # 2) scan CLOSED 5m bars + manage tick exits/triggers with fresh prices
        prices = {}
        for sym in self.symbols:
            try:
                self.scan_5m(sym)
                s = self.scan[sym]
                prices[sym] = s["current_price"]
                fresh = not self._market_is_stale(sym)
                if sym in self.positions and fresh:
                    # Unified exits on fresh current_price: stop-first, first-target
                    # partial + breakeven/trailing runner, daily regime flip.
                    self._manage_position(sym)
                if (fresh and not self.halted and sym not in self.positions
                        and not self._daily_stale.get(sym)):
                    side, msg = self._trigger(sym)
                    if side != 0:
                        bar_open = s.get("bar_open_time")
                        if not self._claim_entry_bar(sym, side, bar_open):
                            continue
                        allowed, reason = evaluate_entry_filters(
                            sym, side, self._research_ctx.get(sym, {}))
                        if not allowed:
                            key = (sym, side, reason)
                            now = time.time()
                            if now - self._filter_log.get(key, 0.0) >= 300.0:
                                self._filter_log[key] = now
                                self._log(f"{sym.split('/')[0]} entry BLOCKED "
                                          f"(Phase 16): {reason}")
                        else:
                            self._open(sym, side)
                            if sym in self.positions:
                                self._log(msg)
            except Exception as e:
                self._scan_stale[sym] = True
                console.print(f"[dim]scan failed {sym}: {type(e).__name__} {str(e)[:100]}[/]")
        # 3) session metrics + circuit breaker (flattens positions when tripped)
        self._mark_equity(prices)
        self._circuit_breaker()
        if self.halted:
            console.print("[bold red]CIRCUIT BREAKER ACTIVE - no new entries; "
                          "positions flattened and daily halt resets next UTC day.[/]")

    def run(self):
        self.refresh_daily()
        console.print(f"[bold cyan]MIMIR-9 LIVE PAPER | mode={self.live and 'TESTNET' or 'SIM'} | "
                      f"scan every {settings.PAPER_SCAN_SECONDS}s[/]")
        try:
            while True:
                self.tick()
                time.sleep(settings.PAPER_SCAN_SECONDS)
        except KeyboardInterrupt:
            console.print("\n[dim]paper trader stopped[/]")
        self.session["pnl_today"] = self.session["equity"] - self.session["day_start_equity"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--once", action="store_true", help="single tick (CI-safe)")
    ap.add_argument("--cycles", type=int, default=0)
    args = ap.parse_args()
    trader = PaperTrader()
    if args.once:
        trader.refresh_daily()
        trader.tick()
        console.print(f"[green]once complete | equity {trader.session['equity']:.2f} | "
                      f"pnl_today {trader.session['pnl_today']:+.2f}[/]")
    elif args.cycles:
        trader.refresh_daily()
        for _ in range(args.cycles):
            trader.tick()
            time.sleep(settings.PAPER_SCAN_SECONDS)
            if trader.halted:
                break
        console.print(f"[green]{args.cycles} cycles complete | equity {trader.session['equity']:.2f}[/]")
    else:
        trader.run()
