"""MIMIR-9 Phase 12: Live Paper Deployment (No Council).

The raw Phase 11 strategy (Daily Regime + 5M Pullback) is the final strategy.
This module runs it LIVE against Binance USDT-M TESTNET futures:

  * every 4 hours  : fetch 1D candles -> Daily EMA(20) / ATR(14) -> regime per alt
  * every 5 seconds: fetch 5M candles -> 5M RSI(14) / EMA(20) -> trigger check
  * LONG  : Bullish regime AND RSI<35 AND close<=EMA(20)   -> market LONG
  * SHORT : Bearish regime AND RSI>65 AND close>=EMA(20)   -> market SHORT
  * sizing: 10 USDT notional per trade
  * SL    : stop-loss order at Entry -/+ (1.5 x Daily ATR)
  * exit  : if the Daily regime flips against the position -> close immediately
  * safety: max 1 position per alt; circuit breaker if paper daily P&L < -$50

Modes:
  * TESTNET  : BINANCE_TESTNET_API_KEY/SECRET set -> real testnet orders via ccxt
  * SIM      : no keys -> local fills (same logic, no network orders)

Run standalone:   python paper_trader.py
"""
import sys, os, time, argparse, uuid
from datetime import datetime, date
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import pandas as pd
import ccxt
from rich.console import Console

from config import settings
from features.indicators import ema, atr, rsi

console = Console()

BULL = "BULL"
BEAR = "BEAR"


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
    """Fetch OHLCV via ccxt and return a DataFrame indexed by UTC dt."""
    rows = ex.fetch_ohlcv(symbol, timeframe, limit=limit)
    if not rows:
        raise RuntimeError(f"No OHLCV for {symbol} {timeframe}")
    df = pd.DataFrame(rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    return df.set_index("ts").sort_index()


class PaperTrader:
    def __init__(self, symbols=None, position_usd=None):
        self.symbols = symbols or settings.SYMBOLS
        self.position_usd = position_usd or settings.PAPER_POSITION_USD
        self.api_key = settings.BINANCE_TESTNET_API_KEY
        self.secret = settings.BINANCE_TESTNET_SECRET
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
        self.scan = {}             # symbol -> dict(close, rsi, ema20, ema_dist_pct, status)
        self.alerts = []           # rolling alert log (newest last)
        self.session = {
            "day": date.today().isoformat(),
            "start_equity": settings.PAPER_START_BALANCE,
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

    # --------------------------------------------------------------- helpers
    def _now(self):
        return datetime.now().strftime("%H:%M:%S")

    def _log(self, msg):
        line = f"[{self._now()}] {msg}"
        self.alerts.append(line)
        self.alerts = self.alerts[-50:]
        console.print(line)

    def _mark_equity(self, prices):
        eq = self.session["start_equity"] + self._realized
        for sym, pos in self.positions.items():
            px = prices.get(sym, pos["entry"])
            upnl = (px - pos["entry"]) * pos["qty"] * pos["side"]
            eq += upnl
        self.session["equity"] = eq
        self.session["pnl_today"] = eq - self.session["start_equity"]

    def _circuit_breaker(self):
        if self.session["pnl_today"] <= settings.PAPER_CIRCUIT_BREAKER_USD:
            self.halted = True
            self.status = "HALTED"
            self._log("CIRCUIT BREAKER TRIGGERED (paper daily P&L below -$50)")

    # ------------------------------------------------------- daily regime (4h)
    def refresh_daily(self):
        self._log("Refreshing Daily EMA(20)/ATR(14) regimes...")
        for sym in self.symbols:
            try:
                daily = _candles(self.ex, self.data_symbol[sym], "1d", limit=60)
                close = daily["close"]
                ema20 = ema(close, settings.DAILY_EMA).iloc[-1]
                atr14 = atr(daily, settings.DAILY_ATR_PERIOD).iloc[-1]
                regime = BULL if close.iloc[-1] > ema20 else BEAR
                self.regimes[sym] = regime
                self.daily_atr[sym] = float(atr14)
                self.daily_ema[sym] = float(ema20)
                self._log(f"{sym.split('/')[0]} regime={regime} close={close.iloc[-1]:.4f} "
                          f"EMA20={ema20:.4f} DailyATR={atr14:.4f}")
            except Exception as e:
                self._log(f"daily refresh failed {sym}: {type(e).__name__} {str(e)[:120]}")
        self._last_daily_refresh = time.time()

    # ------------------------------------------------------------ 5M scanner
    def scan_5m(self, sym):
        candle = _candles(self.ex, self.data_symbol[sym], "5m", limit=100)
        close = candle["close"]
        rsi14 = rsi(close, settings.RSI_PERIOD).iloc[-1]
        ema20_5m = ema(close, settings.EXEC_EMA).iloc[-1]
        last_close = float(close.iloc[-1])
        self.scan[sym] = {
            "close": last_close,
            "rsi": float(rsi14),
            "ema20": float(ema20_5m),
            "ema_dist_pct": (last_close / ema20_5m - 1.0) * 100.0 if ema20_5m else 0.0,
        }

    def _trigger(self, sym):
        s = self.scan.get(sym)
        regime = self.regimes.get(sym)
        if not s or not regime:
            return 0, ""
        rsi14, close, ema20_5m = s["rsi"], s["close"], s["ema20"]
        if regime == BULL and rsi14 < settings.EXEC_RSI_LONG and close <= ema20_5m:
            return 1, f"{sym.split('/')[0]} 5M RSI {rsi14:.1f} < 35, close {close:.4f} <= EMA20, BULL regime -> LONG"
        if regime == BEAR and rsi14 > settings.EXEC_RSI_SHORT and close >= ema20_5m:
            return -1, f"{sym.split('/')[0]} 5M RSI {rsi14:.1f} > 65, close {close:.4f} >= EMA20, BEAR regime -> SHORT"
        return 0, ""

    # ----------------------------------------------------------- live actions
    def _open(self, sym, side):
        if sym in self.positions:
            return
        px = self.scan[sym]["close"]
        qty = self.position_usd / px
        sl_dist = settings.PAPER_SL_DAILY_ATR * self.daily_atr.get(sym, px * 0.03)
        sl_price = px - sl_dist if side == 1 else px + sl_dist
        order_id = sl_order_id = None

        if self.live:
            futsym = self.order_symbol[sym]
            try:
                qty = float(self.ex.amount_to_precision(futsym, qty))
                order = self.ex.create_market_order(futsym, side == 1 and "buy" or "sell", qty)
                order_id = order.get("id")
                px = float(order.get("price") or px)
                sl_order = self.ex.create_order(
                    futsym, "STOP_MARKET", side == 1 and "sell" or "buy", qty,
                    None, {"stopPrice": sl_price, "reduceOnly": True})
                sl_order_id = sl_order.get("id")
            except Exception as e:
                self._log(f"order failed {sym}: {type(e).__name__} {str(e)[:160]}")
                return

        self.positions[sym] = {
            "side": side, "qty": qty, "entry": px, "sl": sl_price,
            "daily_atr": self.daily_atr.get(sym, px * 0.03),
            "ts": self._now(), "order_id": order_id, "sl_order_id": sl_order_id,
        }
        self._log(f"{sym.split('/')[0]} {'LONG' if side == 1 else 'SHORT'} EXECUTED @ ${px:.2f} "
                  f"| qty {qty:.4f} | SL ${sl_price:.2f} ({(abs(sl_dist) / px) * 100:.1f}%)")

    def _close(self, sym, reason):
        pos = self.positions.pop(sym, None)
        if not pos:
            return
        px = self.scan.get(sym, {}).get("close", pos["entry"])
        if self.live:
            futsym = self.order_symbol[sym]
            try:
                if pos.get("sl_order_id"):
                    try:
                        self.ex.cancel_order(pos["sl_order_id"], futsym)
                    except Exception:
                        pass
                self.ex.create_order(futsym, "MARKET", pos["side"] == 1 and "sell" or "buy",
                                     pos["qty"], None, {"reduceOnly": True})
            except Exception as e:
                self._log(f"close failed {sym}: {type(e).__name__} {str(e)[:120]}")
        gross = (px - pos["entry"]) * pos["qty"] * pos["side"]
        fee = px * pos["qty"] * settings.FEE_RATE
        pnl = gross - fee
        self._realized += pnl
        self.session["trades_taken"] += 1
        if pnl > 0:
            self.session["wins"] += 1
        else:
            self.session["losses"] += 1
        self._log(f"CLOSE {sym.split('/')[0]} ({reason}) @ ${px:.2f} | P&L {pnl:+.2f} USDT")

    def _check_sl(self, sym):
        pos = self.positions.get(sym)
        s = self.scan.get(sym)
        if not pos or not s:
            return
        if pos["side"] == 1 and s["close"] <= pos["sl"]:
            self._close(sym, "stop_loss")
        elif pos["side"] == -1 and s["close"] >= pos["sl"]:
            self._close(sym, "stop_loss")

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
        if self.halted:
            return
        # 1) daily regime refresh every 4 hours
        if time.time() - self._last_daily_refresh >= settings.DAILY_REFRESH_SECONDS:
            self.refresh_daily()
        # 2) scan 5M + manage positions + triggers for every alt
        prices = {}
        for sym in self.symbols:
            try:
                self.scan_5m(sym)
                prices[sym] = self.scan[sym]["close"]
                if sym in self.positions:
                    self._check_regime_flip(sym)
                    self._check_sl(sym)
                if sym not in self.positions:
                    side, msg = self._trigger(sym)
                    if side != 0:
                        self._open(sym, side)
                        self._log(msg)
            except Exception as e:
                console.print(f"[dim]scan failed {sym}: {type(e).__name__} {str(e)[:100]}[/]")
        # 3) session metrics + circuit breaker
        self._mark_equity(prices)
        self._circuit_breaker()
        if self.halted:
            console.print("[bold red]CIRCUIT BREAKER TRIGGERED - bot halted.[/]")

    def run(self):
        self.refresh_daily()
        console.print(f"[bold cyan]MIMIR-9 LIVE PAPER | mode={self.live and 'TESTNET' or 'SIM'} | "
                      f"scan every {settings.PAPER_SCAN_SECONDS}s[/]")
        try:
            while not self.halted:
                self.tick()
                time.sleep(settings.PAPER_SCAN_SECONDS)
        except KeyboardInterrupt:
            console.print("\n[dim]paper trader stopped[/]")
        self.session["pnl_today"] = self.session["equity"] - self.session["start_equity"]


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
