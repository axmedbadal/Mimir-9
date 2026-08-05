"""PHASE 3: Persist backtest to SQLite, then compute SQN, rolling accuracy, PF."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
from rich.console import Console
from rich.table import Table

from config import settings
from backtest.engine import WalkForwardBacktest
from tracking.database import Tracker
from tracking.accuracy import compute_accuracy, last_trades_table

console = Console()


def main():
    console.print("[bold cyan]=== PHASE 3 | TRACKING DB + ACCURACY ENGINE ===[/]")
    t0 = time.time()
    tracker = Tracker()
    bt = WalkForwardBacktest(symbols=settings.SYMBOLS, data_cache=True)
    result = bt.run(progress=lambda m: console.print(f"[dim]{m}[/]"))

    # persist
    if result.trades:
        for tr in result.trades:
            tracker.insert_trade(tr)
    console.print(f"[green]Persisted {tracker.count()} trades to {settings.DB_PATH}[/]")

    acc = compute_accuracy(result.trades, windows=(50, 100))
    console.print("\n[bold cyan]===== SQN & ACCURACY =====[/]")
    t = Table(title="Post-trade analytics (computed from recorded outcomes)")
    t.add_column("Metric", style="cyan")
    t.add_column("Value", style="green")
    for k, v in acc.items():
        t.add_row(str(k), str(v))
    console.print(t)

    last_trades_table(result.trades, n=20, console=console)

    m = result.metrics()
    console.print(f"[bold yellow]Combined return: {m['total_return_pct']}% | "
                  f"Max DD: {m['max_drawdown_pct']}% | Trades: {m['trades']}[/]")
    console.print(f"[dim]Elapsed {time.time()-t0:.1f}s[/]")
    tracker.close()


if __name__ == "__main__":
    main()