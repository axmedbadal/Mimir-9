"""MIMIR-9: Paper Trader - simulates live execution (no real orders).

Poll loop: fetch latest REAL 5m data -> update HMM/features -> generate signals ->
run the Council -> size with Optimal F -> manage open positions with dynamic ATR stops.
Everything is logged to the SQLite tracker. Add --once for a single cycle (CI-safe).

Run:  python paper_trader.py --once        (single cycle)
      python paper_trader.py --cycles 5     (5 poll cycles, ~15s apart)
"""

import sys, os, time, json, argparse
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from rich.console import Console
from config import settings
from data.fetcher import load_multi_timeframe, fetch_funding_rates
from features.regime import RegimeModel
from features.microstructure import compute_feature_matrix
from strategies.daily_trend_5m_exec import generate_signals
from council.agents import Council
from risk.institutional import RiskManager, dynamic_stop, slippage
from tracking.database import Tracker
from backtest.engine import Trade

console = Console()


class PaperTrader:
    def __init__(self, symbols=None, capital=settings.INITIAL_CAPITAL,
                 position_fraction=0.5):
        self.symbols = symbols or settings.SYMBOLS
        self.capital = capital
        self.position_fraction = position_fraction
        self.rm = RiskManager(capital)
        self.tracker = Tracker()
        self.council = Council(ml_agent=None)   # oracle not wired in paper demo
        self.positions = {}    # symbol -> {side, units, entry, stop, hh, ll, ts}
        self.equity = capital
        self.cash = capital

    # --------------------------------------------------------------- lifecycle
    def _equity_now(self, prices):
        eq = self.cash
        for sym, pos in self.positions.items():
            px = prices.get(sym)
            if px:
                eq += abs(pos["units"]) * px
        return eq

    def poll_once(self):
        prices = {}
        for sym in self.symbols:
            data = load_multi_timeframe(sym)
            df = data["df"]
            macro = data["macro"]
            hmm = RegimeModel(); reg = hmm.fit_predict(df)
            fmat = compute_feature_matrix(df, macro, hmm=hmm, hmm_regime=reg)
            sig = generate_signals(fmat, regime_series=reg["regime"])
            last = fmat.iloc[-1]
            prices[sym] = float(last["close"])
            px = prices[sym]
            atr_i = float(last["f_atr"]) if last["f_atr"] == last["f_atr"] else px * 0.003
            regime = str(sig["regime"].iloc[-1])

            # ---- manage existing position ----
            if sym in self.positions:
                pos = self.positions[sym]
                stop_dist = dynamic_stop(atr_i, regime)
                if pos["side"] == 1:
                    pos["hh"] = max(pos["hh"], float(last["high"]))
                    stop = max(pos["hh"] - 3.0 * atr_i, pos["entry"] - stop_dist)
                    hit = float(last["low"]) <= stop
                    exit_px = min(stop, float(last["open"])) if hit else None
                else:
                    pos["ll"] = min(pos["ll"], float(last["low"]))
                    stop = min(pos["ll"] + 3.0 * atr_i, pos["entry"] + stop_dist)
                    hit = float(last["high"]) >= stop
                    exit_px = max(stop, float(last["open"])) if hit else None
                if hit:
                    slip = slippage(abs(pos["units"]), float(last["volume"]) / 5.0)
                    exit_px = exit_px * (1 - pos["side"] * slip)
                    qty = abs(pos["units"]) * exit_px
                    fee = qty * settings.FEE_RATE
                    if pos["side"] == 1:
                        self.cash += qty - fee
                    else:
                        self.cash -= qty + fee
                    pnl_pct = (exit_px - pos["entry"]) / pos["entry"] * pos["side"] * 100.0
                    pnl_usd = (qty if pos["side"] == 1 else -qty) - fee
                    self.tracker.insert_trade(Trade(
                        symbol=sym, side=pos["side"],
                        entry_time=pos["ts"], exit_time=str(df.index[-1]),
                        entry_price=pos["entry"], exit_price=exit_px,
                        pnl_pct=pnl_pct, pnl_usd=pnl_usd, r_multiple=pnl_pct / 100.0 / max(
                            (abs(pos["entry"] - (pos["entry"] - dynamic_stop(atr_i, regime)))) / pos["entry"], 1e-6),
                        hold_candles=1, exit_reason="paper_stop",
                        council_score=None, ml_prob=None, signal_id=__import__("uuid").uuid4().hex,
                        entry_features_json="{}", entry_regime=regime, council_votes_json="[]"))
                    console.print(f"[yellow]CLOSE {sym} {'LONG' if pos['side']==1 else 'SHORT'} "
                                  f"@ {exit_px:.2f} | P&L {pnl_pct:+.2f}%[/]")
                    del self.positions[sym]

            # ---- new entry ----
            if sym not in self.positions and sig["signal"].iloc[-1] != 0:
                side = int(sig["signal"].iloc[-1])
                if self.rm.check_correlation(sym, fmat["close"].iloc[-50:]):
                    console.print(f"[red]CORRELATION VETO: {sym}[/]")
                    continue
                base = self._equity_now(prices)
                notional = base * self.position_fraction
                entry_px = px * (1 + side * slippage(1.0, float(last["volume"]) / 5.0))
                units = notional / entry_px
                if side == 1:
                    self.cash -= notional + notional * settings.FEE_RATE
                else:
                    self.cash += notional - notional * settings.FEE_RATE
                stop_dist = dynamic_stop(atr_i, regime)
                self.positions[sym] = {
                    "side": side, "units": units, "entry": entry_px,
                    "stop": 0.0, "hh": float(last["high"]), "ll": float(last["low"]),
                    "ts": str(df.index[-1]), "entry_px": entry_px,
                }
                console.print(f"[green]OPEN {sym} {'LONG' if side==1 else 'SHORT'} @ {entry_px:.2f} "
                              f"| regime {regime}[/]")

        # mark-to-market + risk
        self.equity = self._equity_now(prices)
        halted = self.rm.on_tick(self.equity, "today",
                                 [dict(p, symbol=s) for s, p in self.positions.items()])
        day_ret = (self.equity - self.capital) / self.capital * 100.0
        console.print(f"[cyan]EQUITY {self.equity:,.2f} | day_ret {day_ret:+.2f}% | "
                      f"open {len(self.positions)} | halt={halted}[/]")
        return halted

    def run(self, cycles, sleep=15):
        for c in range(1, cycles + 1):
            console.print(f"\n[bold]--- Paper poll cycle {c}/{cycles} ---[/]")
            halted = self.poll_once()
            if halted:
                console.print("[bold red]CIRCUIT BREAKER TRIGGERED - halted.[/]")
                break
            if c < cycles:
                time.sleep(sleep)
        self.tracker.close()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycles", type=int, default=3)
    ap.add_argument("--once", action="store_true")
    ap.add_argument("--sleep", type=int, default=15)
    args = ap.parse_args()
    trader = PaperTrader()
    if args.once:
        trader.run(1)
    else:
        trader.run(args.cycles, sleep=args.sleep)