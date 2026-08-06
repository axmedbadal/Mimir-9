"""MIMIR-9 Phase 13: Local paper trade tracking & P&L (no exchange orders).

Positions are opened/closed purely from the engine state pushed by main.py.
P&L is computed locally from entry price, current price and quantity
(10 USDT notional per trade), minus a 0.1% taker fee per side.
"""

import time
from datetime import date

FEE_RATE = 0.001            # 0.1% taker fee per side (mirrors config.settings)
POSITION_USD = 10.0         # 10 USDT notional per trade
SL_DAILY_ATR = 1.5          # stop loss = 1.5 x Daily ATR
CIRCUIT_BREAKER = -50.0     # halt paper session below this daily P&L


class PaperTracker:
    """Tracks one position per symbol; SL + regime-flip exits; session metrics."""

    def __init__(self, start_balance=10_000.0, position_usd=POSITION_USD):
        self.start_balance = start_balance
        self.position_usd = position_usd
        self.positions = {}       # symbol -> dict
        self.closed = []          # list of dicts (realized trades)
        self.realized = 0.0
        self.day = date.today().isoformat()
        self.day_start_realized = 0.0
        self.halted = False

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
        self.positions[sym] = {
            "symbol": sym, "side": side, "entry": entry, "qty": qty,
            "size": self.position_usd, "sl": sl,
            "daily_atr": daily_atr, "opened": time.time(),
        }
        return self.positions[sym]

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
            rows.append({
                "pair": sym,
                "side": "LONG" if pos["side"] == 1 else "SHORT",
                "entry": pos["entry"],
                "current_price": px,
                "unrealized_pnl": round(self._unrealized(sym, px), 2),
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
