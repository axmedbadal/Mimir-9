"""PHASE 11: The Institutional Execution Model.

ALPHA lives on the 1D chart (Daily EMA20/ATR14 regime), EXECUTION on the 5M chart
(RSI14/EMA20 pullback triggers). Daily ATR sizes the stop/trail; no time stop - hold
as long as the daily regime is intact.

Phase 14.2 hard conditioning:
  * Vol-conditioned execution (RSI 30/70 + 2.0x DailyATR stop in top-quintile vol).
  * Portfolio constraints: MAX_CONCURRENT_POSITIONS + CORRELATION_VETO_THRESHOLD.
  * -15% max drawdown circuit breaker halts the walk-forward.

Report RAW, each GROSS (0 fees) and NET (settings.FEE_RATE).

Usage:
    python scripts/run_phase11.py             # full walk-forward (all folds)
    python scripts/run_phase11.py --smoke     # fast single-window sanity run
"""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from collections import Counter
from rich.console import Console
from rich.table import Table

from config import settings
from backtest.engine import WalkForwardBacktest

console = Console()

# Phase 11 baseline must be genuinely raw: explicitly disable config-gated
# Phase 16 entry filters even if settings.PHASE16_ENABLED defaults to True.
BASELINE_FILTER = {"enabled": False}

EXIT_CFG = {
    "sl_atr": settings.PAPER_SL_DAILY_ATR,      # base SL = 1.5x DAILY ATR
    "sl_atr_col": "f_sl_atr_mult",              # vol-conditioned multiplier column
    "be_atr": 2.0,                              # stop -> breakeven once 2x ATR in favor
    "trail_atr": settings.EXEC_TRAIL_DAILY_ATR, # trail 2x DAILY ATR behind post-entry HH/LL
    "time_stop": None,                          # NO time stop
    "atr_col": "f_macro_atr14",                 # exit math on the DAILY ATR
    "regime_col": "f_daily_regime",             # hold as long as daily regime is intact
}


def _summary(result):
    m = result.metrics()
    reasons = Counter(t.exit_reason for t in result.trades)
    rr = []
    for t in result.trades:
        if t.pnl_pct > 0:
            rr.append(t.pnl_pct)
    avg_win = sum(rr) / len(rr) if rr else 0.0
    return m, reasons, avg_win


def _report(name, result):
    m, reasons, avg_win = _summary(result)
    console.print(f"\n[bold]{name}[/]")
    t = Table(title=f"{name} (unpadded, {m['trades']} trades)")
    t.add_column("Metric", style="cyan")
    t.add_column("Value", style="green")
    for k in ("trades", "total_return_pct", "max_drawdown_pct", "profit_factor",
              "win_rate_pct", "expectancy_R", "SQN", "avg_hold_candles",
              "longs", "shorts"):
        t.add_row(k, str(m.get(k)))
    t.add_row("avg_win_pct", f"{avg_win:.2f}")
    t.add_row("exit_reasons", str(dict(reasons)))
    if result.halted:
        t.add_row("halted", str(result.halt_cause))
    console.print(t)


def _run(fee_rate, label, smoke=False):
    console.print(f"[dim]running: {label} (fee={fee_rate})...[/]")
    kwargs = dict(symbols=settings.SYMBOLS, data_cache=True,
                  fee_rate=fee_rate, exit_cfg=EXIT_CFG,
                  research_filter=dict(BASELINE_FILTER))
    if smoke:
        # single short fold: train 2000 bars, test 500 bars, step > dataset so
        # exactly one fold is produced (constructor args, not settings mutation)
        kwargs.update(train_candles=2000, test_candles=500, step_candles=100000)
    bt = WalkForwardBacktest(**kwargs)
    res = bt.run(progress=lambda msg: console.print(f"[dim]{msg}[/]"))
    _report(label, res)
    return res


def main():
    console.print("[bold cyan]=== PHASE 11 | INSTITUTIONAL EXECUTION MODEL "
                  "(ALPHA 1D / EXEC 5M) ===[/]")
    t0 = time.time()
    smoke = "--smoke" in sys.argv

    _run(0.0, "GROSS raw", smoke=smoke)
    _run(settings.FEE_RATE, "NET raw", smoke=smoke)

    console.print(f"\n[dim]Elapsed {time.time()-t0:.1f}s[/]")
    console.print("[bold yellow]Gate: GROSS PF > 1.0 AND NET PF > 1.0 required to go live.[/]")


if __name__ == "__main__":
    main()
