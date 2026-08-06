"""MIMIR-9 Phase 12: Live Paper Dashboard (No Council).

Rich live terminal for the LIVE PAPER deployment:
  * Top Bar   : MIMIR-9 LIVE | Regime: [SOL: BULL / XRP: BEAR / ...]
  * Panel 1   : 5M Scanner  - real-time RSI + EMA distance per alt, AMBER near 35/65
  * Panel 2   : Active Positions - entry, current P&L, stop-loss distance
  * Panel 3   : Session Metrics - paper P&L today, trades taken, win rate
  * Panel 4   : Alert Log   - entry/exit/regime/breaker messages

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
from paper_trader import PaperTrader, BULL, BEAR

console = Console()

# RSI proximity band: alert (AMBER) when RSI is within this many points of a trigger
RSI_WARN_BAND = 3.0


def build_layout():
    layout = Layout()
    layout.split_column(
        Layout(name="header", size=3),
        Layout(name="body", ratio=1),
        Layout(name="footer", size=11),
    )
    layout["body"].split_row(
        Layout(name="scanner", ratio=2),
        Layout(name="positions", ratio=2),
        Layout(name="metrics", ratio=2),
    )
    return layout


def render_header(trader):
    segs = []
    for sym in trader.symbols:
        label = settings.SYMBOL_LABEL.get(sym, sym.split("/")[0])
        reg = trader.regimes.get(sym, "?")
        color = "green" if reg == BULL else ("red" if reg == BEAR else "yellow")
        t = Text()
        t.append(f"{label}: ", style="dim")
        t.append(reg, style=f"bold {color}")
        segs.append(t)
    body = Text(" MIMIR-9 LIVE ", style="bold white on blue")
    body.append(" | Regime: [", style="bold cyan")
    for i, s in enumerate(segs):
        if i:
            body.append(" / ")
        body.append_text(s)
    body.append("] ", style="bold cyan")
    mode = "TESTNET" if trader.live else "SIM"
    mcolor = "green" if trader.live else "yellow"
    body.append(f"| Mode: {mode} ", style=f"bold {mcolor}")
    status_color = "red" if trader.halted else ("yellow" if trader.status == "SCANNING" else "green")
    body.append(f"| Status: {trader.status} ", style=f"bold {status_color}")
    return Panel(body, border_style="bright_blue")


def render_scanner(trader):
    t = Table(title="5M SCANNER", box=None)
    t.add_column("Symbol", style="bold")
    t.add_column("RSI(14)")
    t.add_column("Close")
    t.add_column("EMA20")
    t.add_column("EMA dist")
    t.add_column("Regime")
    t.add_column("State")
    for sym in trader.symbols:
        label = settings.SYMBOL_LABEL.get(sym, sym.split("/")[0])
        s = trader.scan.get(sym)
        regime = trader.regimes.get(sym, "?")
        reg_color = "green" if regime == BULL else ("red" if regime == BEAR else "yellow")
        if not s:
            t.add_row(label, "-", "-", "-", "-", Text(regime, style=reg_color), "-")
            continue
        rsi = s["rsi"]
        # AMBER when approaching a trigger threshold
        rsi_color = "white"
        if regime == BULL and (settings.EXEC_RSI_LONG - RSI_WARN_BAND) <= rsi <= settings.EXEC_RSI_LONG:
            rsi_color = "yellow"
        elif regime == BEAR and settings.EXEC_RSI_SHORT <= rsi <= (settings.EXEC_RSI_SHORT + RSI_WARN_BAND):
            rsi_color = "yellow"
        elif (regime == BULL and rsi < settings.EXEC_RSI_LONG) or \
             (regime == BEAR and rsi > settings.EXEC_RSI_SHORT):
            rsi_color = "green"
        dist = s["ema_dist_pct"]
        dist_color = "green" if dist > 0 else "red"
        state = "TRIGGER" if sym in trader.positions else "watching"
        t.add_row(label,
                  Text(f"{rsi:.1f}", style=f"bold {rsi_color}"),
                  f"{s['close']:.4f}",
                  f"{s['ema20']:.4f}",
                  Text(f"{dist:+.2f}%", style=dist_color),
                  Text(regime, style=reg_color),
                  state)
    return Panel(t, title="[bold]PANEL 1 | 5M SCANNER[/]", border_style="cyan")


def render_positions(trader):
    t = Table(title="ACTIVE POSITIONS", box=None)
    t.add_column("Symbol", style="bold")
    t.add_column("Side")
    t.add_column("Entry")
    t.add_column("Current")
    t.add_column("P&L (USDT)")
    t.add_column("Stop")
    t.add_column("SL dist")
    t.add_column("Daily ATR")
    if not trader.positions:
        t.add_row(Text("no open positions", style="dim"), "", "", "", "", "", "", "")
    for sym, pos in trader.positions.items():
        label = settings.SYMBOL_LABEL.get(sym, sym.split("/")[0])
        px = trader.scan.get(sym, {}).get("close", pos["entry"])
        upnl = (px - pos["entry"]) * pos["qty"] * pos["side"]
        pnl_color = "green" if upnl >= 0 else "red"
        side_txt = "LONG" if pos["side"] == 1 else "SHORT"
        side_color = "green" if pos["side"] == 1 else "red"
        sl_dist_pct = abs(px - pos["sl"]) / pos["entry"] * 100.0
        t.add_row(label,
                  Text(side_txt, style=f"bold {side_color}"),
                  f"{pos['entry']:.4f}",
                  f"{px:.4f}",
                  Text(f"{upnl:+.2f}", style=f"bold {pnl_color}"),
                  f"{pos['sl']:.4f}",
                  f"{sl_dist_pct:.2f}%",
                  f"{pos['daily_atr']:.4f}")
    return Panel(t, title="[bold]PANEL 2 | ACTIVE POSITIONS[/]", border_style="magenta")


def render_metrics(trader):
    t = Table(title="SESSION METRICS", box=None)
    s = trader.session
    pnl = s["pnl_today"]
    pnl_color = "green" if pnl >= 0 else "red"
    trades = s["trades_taken"]
    wins = s["wins"]
    win_rate = wins / trades * 100.0 if trades else 0.0
    t.add_row("Equity", Text(f"${s['equity']:,.2f}", style="bold white"))
    t.add_row("Paper P&L today", Text(f"{pnl:+.2f} USDT", style=f"bold {pnl_color}"))
    t.add_row("Trades taken", str(trades))
    t.add_row("Wins / Losses", f"{wins} / {s['losses']}")
    t.add_row("Win rate", Text(f"{win_rate:.1f}%", style="bold yellow"))
    t.add_row("Circuit limit", f"${settings.PAPER_CIRCUIT_BREAKER_USD:.0f}")
    t.add_row("Daily regimes", ", ".join(f"{settings.SYMBOL_LABEL.get(s, s.split('/')[0])}:{trader.regimes.get(s, '?')}"
                                         for s in trader.symbols))
    if trader.halted:
        t.add_row(Text("CIRCUIT BREAKER", style="bold red on black"), "HALTED")
    return Panel(t, title="[bold]PANEL 3 | SESSION METRICS[/]", border_style="green")


def render_alert_log(trader):
    lines = trader.alerts[-9:]
    if not lines:
        lines = ["no alerts yet..."]
    log = "\n".join(lines)
    return Panel(Text(log), title="[bold]PANEL 4 | ALERT LOG[/]", border_style="yellow")


def main(refresh_seconds=None, cycles=0):
    refresh_seconds = refresh_seconds or settings.PAPER_SCAN_SECONDS
    trader = PaperTrader()
    trader.refresh_daily()
    layout = build_layout()
    iteration = 0
    try:
        with Live(layout, console=console, refresh_per_second=2, screen=True):
            while not trader.halted:
                trader.tick()
                trader.status = "SCANNING"
                layout["header"].update(render_header(trader))
                layout["scanner"].update(render_scanner(trader))
                layout["positions"].update(render_positions(trader))
                layout["metrics"].update(render_metrics(trader))
                layout["footer"].update(render_alert_log(trader))
                iteration += 1
                if cycles and iteration >= cycles:
                    break
                time.sleep(refresh_seconds)
    except KeyboardInterrupt:
        pass
    finally:
        console.print("\n[dim]dashboard stopped[/]")


if __name__ == "__main__":
    main()
