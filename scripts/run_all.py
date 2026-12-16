"""MIMIR-9: master runner - executes every phase end-to-end.

Usage:
    python scripts/run_all.py            # full pipeline (~6-8 min, uses cached data)
    python scripts/run_all.py --smoke    # import/smoke checks only (fast)
"""

import sys, os, importlib, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
console = Console()

MODULES = [
    "config.settings",
    "data.fetcher",
    "features.indicators",
    "features.regime",
    "features.microstructure",
    "strategies.daily_trend_5m_exec",
    "backtest.engine",
    "tracking.database",
    "tracking.accuracy",
    "ml.transformer_model",
    "council.agents",
    "statarb.kalman_spread",
    "risk.institutional",
    "risk.research_filters",
    "web.core.engine",
    "web.core.tracker",
    "intelligence.market_intelligence",
    "intelligence.research_context",
    "web.main",
    "paper_trader",
]


def smoke():
    console.print("[bold cyan]=== MIMIR-9 module import / smoke check ===[/]")
    for m in MODULES:
        importlib.import_module(m)
        console.print(f"  [green]OK[/] {m}")
    console.print("[bold green]All modules import cleanly.[/]")


def main():
    if "--smoke" in sys.argv:
        smoke()
        return
    t0 = time.time()
    smoke()
    console.print("\n[bold cyan]PHASE 1: data + features + HMM...[/]")
    exec(open(os.path.join("scripts", "test_phase1.py"), encoding="utf-8").read())
    console.print("\n[bold cyan]PHASE 2: raw walk-forward backtest...[/]")
    exec(open(os.path.join("scripts", "run_phase2.py"), encoding="utf-8").read())
    console.print("\n[bold cyan]PHASE 3: tracking DB + accuracy...[/]")
    exec(open(os.path.join("scripts", "run_phase3.py"), encoding="utf-8").read())
    console.print("\n[bold cyan]PHASE 4: oracle transformer research + raw NET backtest...[/]")
    exec(open(os.path.join("scripts", "run_phase4.py"), encoding="utf-8").read())
    console.print(f"\n[bold green]All phases complete in {time.time()-t0:.0f}s[/]")


if __name__ == "__main__":
    main()