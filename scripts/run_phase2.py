"""PHASE 2: Build Dynamic MR strategy + strict walk-forward backtest. Report RAW metrics."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from rich.console import Console

from config import settings
from backtest.engine import WalkForwardBacktest

console = Console()


def main():
    console.print("[bold cyan]=== PHASE 2 | DYNAMIC MEAN REVERSION + WALK-FORWARD BACKTEST ===[/]")
    t0 = time.time()
    bt = WalkForwardBacktest(symbols=settings.SYMBOLS, data_cache=True)
    result = bt.run(progress=lambda m: console.print(f"[dim]{m}[/]"))
    m = result.report()
    console.print(f"[dim]Elapsed: {time.time()-t0:.1f}s | Symbols: {settings.SYMBOLS} "
                  f"| Timeframe: {settings.TIMEFRAME}[/]")
    console.print("\n[bold yellow]THIS IS THE RAW, UNPADDED RESULT. "
                  "If it loses money, that is the truth.[/]")


if __name__ == "__main__":
    main()