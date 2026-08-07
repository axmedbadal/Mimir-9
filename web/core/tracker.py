"""MIMIR-9 Phase 13.4: Local paper trade tracking & P&L with SQLite persistence.

Positions are opened/closed purely from the engine state pushed by main.py.
P&L is computed locally from entry price, current price and quantity
(10 USDT notional per trade), minus a 0.1% taker fee per side.

Open positions survive server restarts: they are persisted to the shared
tracking/mimir.db SQLite database (dedicated `paper_positions` table, so the
existing backtest `trades` schema is untouched) and reloaded on startup.
"""

import os
import sqlite3
import time
from datetime import date

FEE_RATE = 0.001            # 0.1% taker fee per side (mirrors config.settings)
POSITION_USD = 10.0         # 10 USDT notional per trade
SL_DAILY_ATR = 1.5          # stop loss = 1.5 x Daily ATR
CIRCUIT_BREAKER = -50.0     # halt paper session below this daily P&L

try:
    from config import settings
    DB_PATH = settings.DB_PATH
except Exception:
    DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "tracking", "mimir.db")
DB_PATH = os.path.abspath(DB_PATH)

PAPER_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_positions (
    symbol         TEXT PRIMARY KEY,
    side           INTEGER,
    entry          REAL,
    qty            REAL,
    size           REAL,
    sl             REAL,
    daily_atr      REAL,
    opened         REAL,
    status         TEXT DEFAULT 'open',
    unrealized_pnl REAL,
    exit_price     REAL,
    exit_reason    TEXT,
    pnl_usd        REAL,
    closed_at      REAL
);
"""


class PaperTracker:
    """Tracks one position per symbol; SL + regime-flip exits; session metrics."""

    def __init__(self, start_balance=10_000.0, position_usd=POSITION_USD,
                 db_path=None):
        self.start_balance = start_balance
        self.position_usd = position_usd
        self.positions = {}       # symbol -> dict
        self.closed = []          # list of dicts (realized trades)
        self.realized = 0.0
        self.day = date.today().isoformat()
        self.day_start_realized = 0.0
        self.halted = False

        os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
        self.db_path = os.path.abspath(db_path) if db_path else DB_PATH
        self.conn = sqlite3.connect(self.db_path)
        self.conn.execute(PAPER_SCHEMA)
        self.conn.commit()
        self._load_open_positions()

    # ------------------------------------------------------------- persistence
    def _load_open_positions(self):
        """Restore any status='open' trades so they survive a server restart."""
        cur = self.conn.execute(
            "SELECT symbol, side, entry, qty, size, sl, daily_atr, opened "
            "FROM paper_positions WHERE status='open'")
        for sym, side, entry, qty, size, sl, daily_atr, opened in cur.fetchall():
            self.positions[sym] = {
                "symbol": sym, "side": int(side), "entry": float(entry),
                "qty": float(qty), "size": float(size), "sl": float(sl),
                "daily_atr": float(daily_atr), "opened": float(opened),
            }

    def _upsert_open(self, pos):
        self.conn.execute(
            """INSERT INTO paper_positions
               (symbol, side, entry, qty, size, sl, daily_atr, opened, status, unrealized_pnl)
               VALUES (?,?,?,?,?,?,?,?,'open',0)
               ON CONFLICT(symbol) DO UPDATE SET
                 side=excluded.side, entry=excluded.entry, qty=excluded.qty,
                 size=excluded.size, sl=excluded.sl, daily_atr=excluded.daily_atr,
                 opened=excluded.opened, status='open'""",
            (pos["symbol"], pos["side"], pos["entry"], pos["qty"],
             pos["size"], pos["sl"], pos["daily_atr"], pos["opened"]))
        self.conn.commit()

    def _update_unrealized(self, sym, pnl):
        self.conn.execute(
            "UPDATE paper_positions SET unrealized_pnl=? WHERE symbol=? AND status='open'",
            (pnl, sym))
        self.conn.commit()

    def _mark_closed(self, pos, exit_price, reason, pnl):
        self.conn.execute(
            """UPDATE paper_positions SET status='closed', unrealized_pnl=0,
               exit_price=?, exit_reason=?, pnl_usd=?, closed_at=? WHERE symbol=?""",
            (exit_price, reason, pnl, time.time(), pos["symbol"]))
        self.conn.commit()

    # ------------------------------------------------------------- lifecycle
    def _roll_day(self):
        today = date.today().isoformat()
        if today != self.day:
            self.day = today
            self.day_start_realized = self.realized

    # ------------------------------------------------------------- positions
    def open_position(self, sym, side, entry, daily_atr):
        """Open a paper position sized to POSITION_USD notional."""
        if sym in self.positions:
            return None
        qty = self.position_usd / entry
        sl = entry - SL_DAILY_ATR * daily_atr if side == 1 else entry + SL_DAILY_ATR * daily_atr
        pos = {
            "symbol": sym, "side": side, "entry": entry, "qty": qty,
            "size": self.position_usd, "sl": sl,
            "daily_atr": daily_atr, "opened": time.time(),
        }
        self.positions[sym] = pos
        self._upsert_open(pos)
        return pos

    def _unrealized(self, sym, price):
        pos = self.positions.get(sym)
        if not pos:
            return 0.0
        return (price - pos["entry"]) * pos["qty"] * pos["side"]

    def active_positions(self, state):
        """List of currently open positions for the frontend.

        Each entry: pair, side (LONG/SHORT), entry, current_price,
        unrealized_pnl (USDT) and stop loss. Unrealized uses the latest
        live close from the engine state, inverted for SHORTs.
        """
        rows = []
        for sym, pos in self.positions.items():
            px = state.get(sym, {}).get("close")
            if px is None:
                continue
            upnl = round(self._unrealized(sym, px), 2)
            self._update_unrealized(sym, upnl)   # persist live P&L (5s loop)
            rows.append({
                "pair": sym,
                "side": "LONG" if pos["side"] == 1 else "SHORT",
                "entry": pos["entry"],
                "current_price": px,
                "unrealized_pnl": upnl,
                "sl": pos["sl"],
                "size": pos["size"],
            })
        return rows

    def manage(self, state):
        """Called every tick with the engine state dict (per symbol).

        Closes positions on: SL hit OR daily regime flip against the position.
        Returns a list of (symbol, side, reason, pnl_usd, exit_price) closures
        this tick, so callers can log e.g. "ADA LONG CLOSED @ $0.1800".
        """
        self._roll_day()
        closures = []
        for sym in list(self.positions.keys()):
            st = state.get(sym)
            if not st or st.get("close") is None:
                continue
            px = st["close"]
            pos = self.positions[sym]
            hit_sl = (pos["side"] == 1 and px <= pos["sl"]) or \
                     (pos["side"] == -1 and px >= pos["sl"])
            reg = st.get("regime")
            flip = (pos["side"] == 1 and reg == "BEAR") or \
                   (pos["side"] == -1 and reg == "BULL")
            if hit_sl:
                reason = "STOP LOSS"
                pnl = self._close(sym, px, reason, pos["sl"])
                closures.append((sym, pos["side"], reason, pnl, pos["sl"]))
            elif flip:
                reason = "REGIME FLIP"
                pnl = self._close(sym, px, reason)
                closures.append((sym, pos["side"], reason, pnl, px))
        return closures

    def _close(self, sym, price, reason, fill=None):
        pos = self.positions.pop(sym)
        fill_px = fill if fill is not None else price
        gross = (fill_px - pos["entry"]) * pos["qty"] * pos["side"]
        fee = fill_px * pos["qty"] * FEE_RATE
        pnl = gross - fee
        self.realized += pnl
        self._last_pnl = pnl
        self._mark_closed(pos, fill_px, reason, pnl)
        self.closed.append({
            "symbol": sym, "side": pos["side"],
            "entry": pos["entry"], "exit": fill_px,
            "pnl_usd": pnl, "reason": reason,
            "closed": time.time(),
        })
        return pnl

    def equity(self, state):
        """Mark-to-market equity = start balance + realized + open unrealized."""
        open_pnl = 0.0
        for sym in self.positions:
            px = state.get(sym, {}).get("close")
            if px:
                open_pnl += self._unrealized(sym, px)
        return self.start_balance + self.realized + open_pnl

    def metrics(self, state):
        eq = self.equity(state)
        trades = len(self.closed)
        wins = sum(1 for t in self.closed if t["pnl_usd"] > 0)
        losses = trades - wins
        open_pnl = eq - self.start_balance - self.realized
        daily_pnl = eq - self.start_balance
        if daily_pnl <= CIRCUIT_BREAKER:
            self.halted = True
        return {
            "start_balance": self.start_balance,
            "equity": round(eq, 2),
            "realized": round(self.realized, 2),
            "open_pnl": round(open_pnl, 2),
            "daily_pnl": round(daily_pnl, 2),
            "trades_taken": trades,
            "wins": wins,
            "losses": losses,
            "win_rate_pct": round(wins / trades * 100.0, 1) if trades else 0.0,
            "open_positions": len(self.positions),
            "halted": self.halted,
        }
