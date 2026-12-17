"""PHASE 16: research-conditioned entry risk filters - walk-forward validation.

Runs the Phase 11 / 14.2 walk-forward backtest twice on the same real data:
  * BASELINE : exact existing strategy (Phase 16 master switch OFF)
  * FILTERED : PHASE 16 config-gated funding-regime alignment ON

Uses real Binance settled funding-rate history (public, keyless) aligned
causally to the 5m bars: at each bar the latest funding rate with
fundingTime <= bar timestamp is used.  No synthetic data, no look-ahead.

Usage:
    python scripts/run_phase16.py
    python scripts/run_phase16.py --offline-cache   # use existing data/*.csv as-is
"""
import os
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time

import pandas as pd
from rich.console import Console
from rich.table import Table

from config import settings
from backtest.engine import WalkForwardBacktest

console = Console()

EXIT_CFG = {
    "sl_atr": settings.PAPER_SL_DAILY_ATR,
    "sl_atr_col": "f_sl_atr_mult",
    "be_atr": 2.0,
    "trail_atr": settings.EXEC_TRAIL_DAILY_ATR,
    "time_stop": None,
    "atr_col": "f_macro_atr14",
    "regime_col": "f_daily_regime",
}

PHASE16_CFG = {
    "enabled": True,
    "funding_enabled": True,
    "funding_long_min": settings.PHASE16_FUNDING_LONG_MIN,
    "funding_short_max": settings.PHASE16_FUNDING_SHORT_MAX,
    "liquidation_enabled": False,
}


def _use_offline_cache():
    """Read existing real CSV caches without the 6h freshness refetch."""
    import data.fetcher as fetcher

    def cached_loader(symbol, cache=True):
        base = symbol.replace("/", "_")
        df = pd.read_csv(os.path.join(settings.DATA_DIR, f"{base}_{settings.TIMEFRAME}_54000.csv"),
                         index_col=0, parse_dates=True)
        macro = pd.read_csv(os.path.join(settings.DATA_DIR,
                                         f"{base}_{settings.MACRO_TIMEFRAME}_450.csv"),
                            index_col=0, parse_dates=True)
        return {"df": df, "macro": macro}

    fetcher.load_multi_timeframe = cached_loader


def _report(name, result):
    m = result.metrics()
    table = Table(title=f"{name} ({m['trades']} trades)")
    table.add_column("Metric", style="cyan")
    table.add_column("Value", style="green")
    for key in ("trades", "total_return_pct", "max_drawdown_pct", "profit_factor",
                "win_rate_pct", "expectancy_R", "SQN", "avg_hold_candles",
                "longs", "shorts"):
        table.add_row(key, str(m.get(key)))
    if result.filter_blocked:
        table.add_row("blocked_signal_bars", str(result.filter_blocked))
    if result.halted:
        table.add_row("halted", str(result.halt_cause))
    console.print(table)
    return m


def main():
    offline = "--offline-cache" in sys.argv
    if offline:
        _use_offline_cache()
        console.print("[dim]using existing real CSV data cache as-is[/]")
    t0 = time.time()
    console.print("[bold cyan]=== PHASE 16 | RESEARCH-CONDITIONED RISK FILTERS "
                  "(WALK-FORWARD VALIDATION) ===[/]")
    console.print(f"[dim]funding alignment: LONG requires funding >= "
                  f"{PHASE16_CFG['funding_long_min']:+.6f}, SHORT requires funding <= "
                  f"{PHASE16_CFG['funding_short_max']:+.6f} (per 8h)[/]")

    # Baseline must be the exact Phase 11/14.2 strategy even when the
    # Phase 16 settings defaults are enabled.
    base_res = WalkForwardBacktest(
        symbols=settings.SYMBOLS, data_cache=True, fee_rate=settings.FEE_RATE,
        exit_cfg=EXIT_CFG, research_filter={"enabled": False},
    ).run(progress=lambda m: console.print(f"[dim]baseline  {m}[/]"))
    base_m = _report("BASELINE (Phase 11/14.2)", base_res)

    filt_res = WalkForwardBacktest(
        symbols=settings.SYMBOLS, data_cache=True, fee_rate=settings.FEE_RATE,
        exit_cfg=EXIT_CFG, research_filter=PHASE16_CFG,
    ).run(progress=lambda m: console.print(f"[dim]filtered  {m}[/]"))
    filt_m = _report("FILTERED (Phase 16 funding alignment)", filt_res)

    console.print(f"\n[dim]Elapsed {time.time() - t0:.1f}s[/]")
    delta = {k: (filt_m[k] - base_m[k]) for k in
             ("trades", "total_return_pct", "max_drawdown_pct", "profit_factor",
              "expectancy_R")}
    console.print(f"[bold]Delta (filtered - baseline):[/] {delta}")


if __name__ == "__main__":
    main()
