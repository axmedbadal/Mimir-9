"""MIMIR-9: Rich terminal dashboard (updates every 3 seconds).

Layout: top status bar; left = live price/indicators/HMM; center = Council votes +
verdict; right = portfolio/equity/rolling accuracy (big); bottom = scrolling trade log.
Run:  python -m dashboard.terminal
"""

import sys, os, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.table import Table
from rich.text import Text
from rich.console import Console, Group

from config import settings
from data.fetcher import load_multi_timeframe
from features.regime import RegimeModel
from features.microstructure import compute_feature_matrix
from strategies.daily_trend_5m_exec import generate_signals
from council.agents import Council, MarketState
from tracking.database import Tracker
from tracking.accuracy import compute_accuracy

console = Console()

SYM = settings.SYMBOLS[0]


def _fmt(v, p=2):
    try:
        if v is None or (isinstance(v, float) and np.isnan(v)):
            return "n/a"
        return f"{float(v):.{p}f}"
    except (TypeError, ValueError):
        return "n/a"


def build_layout():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body", ratio=1),
        Layout(name="footer", size=10),
    )
    layout["body"].split_row(
        Layout(name="left", ratio=3),
        Layout(name="center", ratio=4),
        Layout(name="right", ratio=3),
    )
    return layout


def render_header(status, regime, price):
    text = Text()
    text.append(" MIMIR-9 ", style="bold white on blue")
    text.append(f" | {SYM} {settings.TIMEFRAME} ", style="bold cyan")
    color = "red" if regime == "HIGH_VOL" else "green"
    text.append(f"| Regime: {regime} ", style=f"bold {color}")
    text.append(f"| Status: {status} ", style="bold yellow")
    text.append(f"| Price {price}", style="bold white")
    return Panel(text, border_style="bright_blue")


def render_left(row):
    t = Table(show_header=False, box=None, expand=True)
    fields = [("Close", _fmt(row.get("close"))),
              ("RSI(14)", _fmt(row.get("f_rsi_14"))),
              ("Z-Score", _fmt(row.get("f_zscore"), 3)),
              ("BB Width", _fmt(row.get("f_bb_width"), 5)),
              ("ATR(14)", _fmt(row.get("f_atr"))),
              ("Vol Delta 20", _fmt(row.get("f_vol_delta_20"), 1)),
              ("Cum Vol Delta", _fmt(row.get("f_cum_vol_delta"), 1)),
              ("Liq std (vol)", _fmt(row.get("f_liq_std_20"), 1)),
              ("MACD Hist", _fmt(row.get("f_macd_hist"), 5)),
              ("EMA gap 50/200", _fmt(row.get("f_ema_gap_50_200"), 5)),
              ("Macro trend", _fmt(row.get("f_macro_trend"), 0)),
              ("P(high vol)", _fmt(row.get("f_regime_highvol_proba"), 3)),
              ("Funding", _fmt(row.get("f_funding"), 6)),
              ("Dyn Z thresh", _fmt(row.get("f_dyn_z_thresh"))),
              ]
    for k, v in fields:
        t.add_row(Text(k, style="dim"), Text(v, style="bold white"))
    return Panel(t, title="[bold]THE WELL - LIVE INDICATORS[/]", border_style="cyan")


def render_center(decision, verdict_color):
    votes = decision["votes"]
    t = Table(title="Council Votes", box=None)
    t.add_column("Agent")
    t.add_column("Vote")
    t.add_column("Conf")
    t.add_column("Weight")
    color_map = {1: "green", -1: "red", 0: "yellow"}
    lbl = {1: "LONG", -1: "SHORT", 0: "WAIT"}
    for d in votes:
        c = color_map.get(d["vote"], "yellow")
        t.add_row(d["agent"], Text(lbl[d["vote"]], style=f"bold {c}"),
                  f"{d['conf']:.2f}", f"{d['weight']:.2f}")
    vtxt = decision["verdict"]
    vtxt_s = "EXECUTE " + lbl[vtxt] if vtxt != 0 else "NO CONSENSUS"
    verdict = Text(vtxt_s, style=f"bold {verdict_color}")
    return Panel(Group(t, Text("Verdict: ", style="bold"), verdict),
                 title="[bold]THE COUNCIL[/]", border_style="magenta")


def render_right(metrics):
    t = Table(show_header=False, box=None, expand=True)
    t.add_row("Portfolio Equity", Text(f"${settings.INITIAL_CAPITAL:,.2f}", style="bold white"))
    pnl_col = "green" if metrics["cumulative_pnl_pct"] >= 0 else "red"
    t.add_row("Cumulative P&L", Text(f"{metrics['cumulative_pnl_pct']:+.2f}%", style=f"bold {pnl_col}"))
    t.add_row("Max Drawdown", Text(f"{metrics['max_dd_pct']:.2f}%", style="bold red"))
    t.add_row("", "")
    t.add_row(Text("ROLLING ACCURACY (100)", style="bold cyan"),
              Text(f"{metrics['rolling'].get(100) if metrics['rolling'].get(100) is not None else 0.0:.1f}%",
                   style="bold white on black"))
    t.add_row(Text("ROLLING ACCURACY (50)", style="bold cyan"),
              Text(f"{metrics['rolling'].get(50) if metrics['rolling'].get(50) is not None else 0.0:.1f}%",
                   style="bold white on black"))
    t.add_row("Overall Accuracy", Text(f"{metrics['overall_acc_pct']:.1f}%", style="bold yellow"))
    t.add_row("Profit Factor", Text(f"{metrics['profit_factor']:.2f}", style="bold yellow"))
    t.add_row("SQN", Text(f"{metrics['SQN']:.2f}", style="bold yellow"))
    t.add_row("Closed Trades", Text(str(metrics['n_trades']), style="bold"))
    return Panel(t, title="[bold]THE PORTFOLIO[/]", border_style="green")


def render_footer(trades_log):
    log = "\n".join(trades_log[-8:])
    return Panel(Text(log or "no closed trades yet...", style="dim"),
                 title="[bold]LIVE TRADE LOG[/]", border_style="yellow")


def main(refresh_seconds=3, cycles=0):
    tracker = Tracker()
    council = Council(ml_agent=None)
    trades_log = []
    status = "SCANNING"
    layout = build_layout()

    data = None
    try:
        with Live(layout, console=console, refresh_per_second=2, screen=True):
            iteration = 0
            while True:
                # refresh real data (cached to avoid hammering the exchange)
                data = load_multi_timeframe(SYM)
                df, macro = data["df"], data["macro"]
                hmm = RegimeModel(); reg = hmm.fit_predict(df)
                fmat = compute_feature_matrix(df, macro, hmm=hmm, hmm_regime=reg)
                sig = generate_signals(fmat, regime_series=reg["regime"])
                last = fmat.iloc[-1]
                regime = str(sig["regime"].iloc[-1])
                px = float(last["close"])

                # council vote on the most recent completed bar
                row = {c: (float(v) if not (isinstance(v, float) and np.isnan(v)) else np.nan)
                       for c, v in last.items() if c.startswith("f_") and c != "f_fwd_ret"}
                ms = MarketState(row)
                ms.i = len(fmat) - 1
                ms.fmat = fmat
                decision = council.decide(ms, int(sig["signal"].iloc[-1]) if sig["signal"].iloc[-1] != 0 else 0, regime)
                vcolor = "green" if decision["verdict"] == 1 else ("red" if decision["verdict"] == -1 else "yellow")
                if decision["verdict"] != 0:
                    status = "EXECUTING" if decision["score"] >= council.threshold else "SCANNING"
                else:
                    status = "SCANNING"

                # portfolio metrics from the tracking DB
                trades = tracker.load_all()
                metrics = compute_accuracy(trades)

                stamp = time.strftime("%H:%M:%S")
                trades_log.append(f"{stamp} | {SYM} | {regime} | council_score {decision['score']:.2f} | px {px:,.2f}")
                trades_log = trades_log[-50:]

                layout["header"].update(render_header(status, regime, f"{px:,.2f}"))
                layout["left"].update(render_left(last))
                layout["center"].update(render_center(decision, vcolor))
                layout["right"].update(render_right(metrics))
                layout["footer"].update(render_footer(trades_log))
                iteration += 1
                if cycles and iteration >= cycles:
                    break
                time.sleep(refresh_seconds)
    except KeyboardInterrupt:
        pass
    finally:
        tracker.close()
        console.print("[dim]dashboard stopped[/]")


if __name__ == "__main__":
    main()