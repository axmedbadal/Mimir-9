"""MIMIR-9 Phase 14: Scale-Out & Trailing Stop paper trading.

Positions open at 10 USDT notional (100% size). On the first target
(entry +/- SL_DAILY_ATR x Daily ATR) 50% of the position is banked as a partial
close and the stop is moved to breakeven, so the remaining 50% ("runner")
can never lose money. The runner stays open until its SL or the daily
regime flips, then the final leg P&L is realised.

Accounting mirrors the backtest assumptions:
  * entry and exit taker fees (``settings.FEE_RATE`` per side)
  * adverse slippage on every fill (``settings.PAPER_SLIPPAGE_RATE``)
  * stops/targets detected on the 5M bar high/low, conservative on gaps and
    when a bar touches both the stop and the target in the same candle.

Open positions, closed/partial trade history and runtime meta state
(peak equity, UTC day-start equity, halt flags, flip cooldowns) are persisted
to the shared tracking/mimir.db SQLite database. Dedicated ``paper_*`` tables
are used so the existing backtest ``trades`` schema is untouched.
"""

import os
import sqlite3
import threading
import time
from datetime import datetime, timezone

import numpy as np

from web.core.engine import fetch_klines, BINANCE_SYMBOLS

try:
    from config import settings
    DB_PATH = settings.DB_PATH
    FEE_RATE = float(settings.FEE_RATE)
    SLIPPAGE_RATE = float(getattr(settings, "PAPER_SLIPPAGE_RATE", settings.BASE_SLIPPAGE))
    POSITION_USD = float(getattr(settings, "PAPER_POSITION_USD", 10.0))
    SL_DAILY_ATR = float(getattr(settings, "EXEC_SL_DAILY_ATR", 1.5))
    CIRCUIT_BREAKER = float(getattr(settings, "PAPER_CIRCUIT_BREAKER_USD", -50.0))
    REGIME_FLIP_COOLDOWN = float(getattr(settings, "REGIME_FLIP_COOLDOWN", 3600.0))
    MAX_CONCURRENT_POSITIONS = getattr(settings, "MAX_CONCURRENT_POSITIONS", 2)
    CORRELATION_VETO_THRESHOLD = getattr(settings, "CORRELATION_VETO_THRESHOLD", 0.7)
    CORR_RETURN_WINDOW = getattr(settings, "CORR_RETURN_WINDOW", 20)
    DAILY_HALT_PCT = getattr(settings, "DAILY_HALT_PCT", -0.05)
    MAX_DD_HALT_PCT = getattr(settings, "MAX_DD_HALT_PCT", -0.15)
except Exception:
    DB_PATH = os.path.join(os.path.dirname(__file__), "..", "..", "tracking", "mimir.db")
    FEE_RATE = 0.001
    SLIPPAGE_RATE = 0.0005
    POSITION_USD = 10.0
    SL_DAILY_ATR = 1.5
    CIRCUIT_BREAKER = -50.0
    REGIME_FLIP_COOLDOWN = 3600.0
    MAX_CONCURRENT_POSITIONS = 2
    CORRELATION_VETO_THRESHOLD = 0.7
    CORR_RETURN_WINDOW = 20
    DAILY_HALT_PCT = -0.05
    MAX_DD_HALT_PCT = -0.15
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
    remaining_qty  REAL,
    remaining_size REAL,
    target         REAL,
    partial_pnl    REAL,
    exit_price     REAL,
    exit_reason    TEXT,
    pnl_usd        REAL,
    closed_at      REAL
);
"""

PAPER_TRADES_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_trades (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    symbol      TEXT,
    side        INTEGER,
    entry       REAL,
    exit        REAL,
    pnl_usd     REAL,
    reason      TEXT,
    closed      REAL,
    partial     INTEGER DEFAULT 0,
    partial_pnl REAL DEFAULT 0,
    total_pnl   REAL
);
"""

PAPER_META_SCHEMA = """
CREATE TABLE IF NOT EXISTS paper_meta (
    key   TEXT PRIMARY KEY,
    value TEXT
);
"""

SCHEMA_MIGRATIONS = [
    ("remaining_qty",  "ALTER TABLE paper_positions ADD COLUMN remaining_qty REAL"),
    ("remaining_size", "ALTER TABLE paper_positions ADD COLUMN remaining_size REAL"),
    ("target",         "ALTER TABLE paper_positions ADD COLUMN target REAL"),
    ("partial_pnl",    "ALTER TABLE paper_positions ADD COLUMN partial_pnl REAL"),
]


def _utc_day():
    return datetime.now(timezone.utc).date().isoformat()


class PaperTracker:
    """Tracks one position per symbol; SL + regime-flip exits; session metrics."""

    def __init__(self, start_balance=10_000.0, position_usd=POSITION_USD,
                 db_path=None):
        self.start_balance = start_balance
        self.position_usd = position_usd
        self.positions = {}       # symbol -> dict
        self.closed = []          # list of dicts (realized trades, chronological)
        self.realized = 0.0
        self.day = _utc_day()
        self.day_start_equity = start_balance
        self.halted = False
        self.halt_reason = None
        self.halt_kind = None     # "daily" (resets next UTC day) or "max_dd"
        self.peak_equity = start_balance
        self._last_pnl = 0.0
        self._lock = threading.RLock()

        raw = os.fspath(db_path) if db_path is not None else DB_PATH
        if raw == ":memory:":
            self.db_path = raw
        else:
            self.db_path = os.path.abspath(raw)
            os.makedirs(os.path.dirname(self.db_path), exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        self.conn.execute(PAPER_SCHEMA)
        self.conn.execute(PAPER_TRADES_SCHEMA)
        self.conn.execute(PAPER_META_SCHEMA)
        self._migrate_schema()
        self.conn.commit()
        self._flip_cooldown = {}     # symbol -> timestamp of last REGIME FLIP exit
        self._load_open_positions()
        self._load_meta()
        self._load_trade_history()
        self._load_flip_cooldowns()

    # ------------------------------------------------------------- schema
    def _migrate_schema(self):
        """Add Phase-14 columns to pre-existing paper_positions tables."""
        have = {r[1] for r in self.conn.execute("PRAGMA table_info(paper_positions)")}
        for col, ddl in SCHEMA_MIGRATIONS:
            if col not in have:
                self.conn.execute(ddl)

    # ------------------------------------------------------------- persistence
    def _load_open_positions(self):
        """Restore any status='open'/'partial' trades so they survive a restart."""
        cur = self.conn.execute(
            "SELECT symbol, side, entry, qty, size, sl, daily_atr, opened, "
            "status, remaining_qty, remaining_size, target, partial_pnl "
            "FROM paper_positions WHERE status IN ('open','partial')")
        for sym, side, entry, qty, size, sl, daily_atr, opened, status, \
                rem_qty, rem_size, target, partial_pnl in cur.fetchall():
            if rem_qty is None:
                rem_qty = qty
            if rem_size is None:
                rem_size = size
            if target is None:   # pre-Phase-14 row: backfill first target
                atr_band = SL_DAILY_ATR * float(daily_atr)
                target = float(entry) + atr_band if int(side) == 1 else float(entry) - atr_band
            self.positions[sym] = {
                "symbol": sym, "side": int(side), "entry": float(entry),
                "qty": float(qty), "size": float(size), "sl": float(sl),
                "daily_atr": float(daily_atr), "opened": float(opened),
                "status": status or "open",
                "remaining_qty": float(rem_qty), "remaining_size": float(rem_size),
                "target": float(target),
                "partial_pnl": float(partial_pnl) if partial_pnl else 0.0,
            }

    def _load_meta(self):
        try:
            rows = dict(self.conn.execute("SELECT key, value FROM paper_meta").fetchall())
        except sqlite3.Error:
            rows = {}

        def _num(key, default):
            try:
                return float(rows[key])
            except (KeyError, TypeError, ValueError):
                return default

        self.peak_equity = _num("peak_equity", self.start_balance)
        self.day = rows.get("day") or _utc_day()
        self.day_start_equity = _num("day_start_equity", self.start_balance)
        self.halted = rows.get("halted", "0") == "1"
        self.halt_reason = rows.get("halt_reason") or None
        self.halt_kind = rows.get("halt_kind") or None

    def _save_meta(self):
        items = {
            "peak_equity": repr(float(self.peak_equity)),
            "day": self.day,
            "day_start_equity": repr(float(self.day_start_equity)),
            "halted": "1" if self.halted else "0",
            "halt_reason": self.halt_reason or "",
            "halt_kind": self.halt_kind or "",
        }
        for key, value in items.items():
            self.conn.execute(
                "INSERT INTO paper_meta(key, value) VALUES(?, ?) "
                "ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                (key, value))
        self.conn.commit()

    def _insert_trade_row(self, symbol, side, entry, exit_px, pnl_usd, reason,
                          closed, partial, partial_pnl, total_pnl):
        self.conn.execute(
            """INSERT INTO paper_trades
               (symbol, side, entry, exit, pnl_usd, reason, closed, partial,
                partial_pnl, total_pnl)
               VALUES (?,?,?,?,?,?,?,?,?,?)""",
            (symbol, side, entry, exit_px, pnl_usd, reason, closed,
             1 if partial else 0, partial_pnl, total_pnl))

    def _load_trade_history(self):
        """Load closed/partial leg history from SQLite and compute realized P&L.

        Seeds the history from legacy ``paper_positions`` rows the first time
        (old databases kept closed rows only in that table) and backfills
        banked partial P&L for legacy ``status='partial'`` positions.
        """
        seeded = self.conn.execute("SELECT COUNT(*) FROM paper_trades").fetchone()[0]
        if seeded == 0:
            cur = self.conn.execute(
                "SELECT symbol, side, entry, exit_price, COALESCE(pnl_usd, 0), "
                "COALESCE(partial_pnl, 0), exit_reason, closed_at "
                "FROM paper_positions WHERE status='closed' AND closed_at IS NOT NULL")
            for sym, side, entry, exit_px, pnl, partial_pnl, reason, closed_at in cur.fetchall():
                total = float(pnl) + float(partial_pnl)
                self._insert_trade_row(
                    sym, side, entry, exit_px, total, reason or "CLOSE",
                    float(closed_at), False, float(partial_pnl), total)
        for sym, pos in self.positions.items():
            pp = float(pos.get("partial_pnl", 0.0) or 0.0)
            if pos.get("status") == "partial" and pp > 0.0:
                have = self.conn.execute(
                    "SELECT COUNT(*) FROM paper_trades WHERE symbol=? AND partial=1",
                    (sym,)).fetchone()[0]
                if have == 0:
                    self._insert_trade_row(
                        sym, pos["side"], pos["entry"], None, pp, "TARGET 50%",
                        float(pos.get("opened", time.time())), True, pp, pp)
        self.conn.commit()
        rows = self.conn.execute(
            "SELECT symbol, side, entry, exit, pnl_usd, reason, closed, partial, "
            "partial_pnl, total_pnl FROM paper_trades ORDER BY closed, id").fetchall()
        self.closed = [{
            "symbol": r[0], "side": r[1], "entry": r[2], "exit": r[3],
            "pnl_usd": float(r[4]) if r[4] is not None else 0.0,
            "reason": r[5], "closed": float(r[6]) if r[6] is not None else 0.0,
            "partial": bool(r[7]),
            "partial_pnl": float(r[8]) if r[8] is not None else 0.0,
            "total_pnl": float(r[9]) if r[9] is not None else float(r[4] or 0.0),
        } for r in rows]
        self.realized = sum(t["pnl_usd"] for t in self.closed)

    def _upsert_open(self, pos):
        self.conn.execute(
            """INSERT INTO paper_positions
               (symbol, side, entry, qty, size, sl, daily_atr, opened, status,
                unrealized_pnl, remaining_qty, remaining_size, target, partial_pnl)
               VALUES (?,?,?,?,?,?,?,?,'open',0,?,?,?,0)
               ON CONFLICT(symbol) DO UPDATE SET
                 side=excluded.side, entry=excluded.entry, qty=excluded.qty,
                 size=excluded.size, sl=excluded.sl, daily_atr=excluded.daily_atr,
                 opened=excluded.opened, status='open', unrealized_pnl=0,
                 remaining_qty=excluded.remaining_qty,
                 remaining_size=excluded.remaining_size,
                 target=excluded.target, partial_pnl=0,
                 exit_price=NULL, exit_reason=NULL, pnl_usd=NULL, closed_at=NULL""",
            (pos["symbol"], pos["side"], pos["entry"], pos["qty"],
             pos["size"], pos["sl"], pos["daily_atr"], pos["opened"],
             pos["remaining_qty"], pos["remaining_size"], pos["target"]))
        self.conn.commit()

    def _mark_partial(self, pos, pnl):
        """Persist a 50% partial close: shrink remaining leg, SL to breakeven."""
        self.conn.execute(
            """UPDATE paper_positions SET status='partial', unrealized_pnl=0,
               remaining_qty=?, remaining_size=?, sl=?, partial_pnl=? WHERE symbol=?""",
            (pos["remaining_qty"], pos["remaining_size"], pos["sl"], pnl,
             pos["symbol"]))
        self.conn.commit()

    def _update_unrealized(self, sym, pnl):
        self.conn.execute(
            "UPDATE paper_positions SET unrealized_pnl=? "
            "WHERE symbol=? AND status IN ('open','partial')",
            (pnl, sym))
        self.conn.commit()

    def _mark_closed(self, pos, exit_price, reason, pnl):
        self.conn.execute(
            """UPDATE paper_positions SET status='closed', unrealized_pnl=0,
               exit_price=?, exit_reason=?, pnl_usd=?, closed_at=? WHERE symbol=?""",
            (exit_price, reason, pnl, time.time(), pos["symbol"]))
        self.conn.commit()

    # ------------------------------------------------------- flip cooldown
    def _load_flip_cooldowns(self):
        """Restore the 1h regime-flip cooldown from closed trades, so a server
        restart does not let the bot immediately re-enter the flipped symbol."""
        now = time.time()
        cur = self.conn.execute(
            "SELECT symbol, closed_at FROM paper_positions "
            "WHERE status='closed' AND exit_reason='REGIME FLIP'")
        for sym, closed_at in cur.fetchall():
            if closed_at and now - float(closed_at) < REGIME_FLIP_COOLDOWN:
                self._flip_cooldown[sym] = float(closed_at)
        for t in self.closed:
            if t.get("reason") == "REGIME FLIP" and not t.get("partial"):
                closed_at = t.get("closed")
                if closed_at and now - closed_at < REGIME_FLIP_COOLDOWN:
                    self._flip_cooldown[t["symbol"]] = max(
                        closed_at, self._flip_cooldown.get(t["symbol"], 0.0))

    def in_flip_cooldown(self, sym):
        """True if a REGIME FLIP closed this symbol within the last hour."""
        t = self._flip_cooldown.get(sym)
        return t is not None and (time.time() - t) < REGIME_FLIP_COOLDOWN

    # ------------------------------------------------------------- lifecycle
    def _sync_day(self, equity_now):
        """UTC day roll: reset day-start equity and any DAILY halt.

        A max-drawdown halt (``halt_kind == 'max_dd'``) is NOT reset
        automatically - it requires manual intervention/restart.
        """
        today = _utc_day()
        if today != self.day:
            self.day = today
            self.day_start_equity = equity_now
            if self.halt_kind == "daily":
                self.halted = False
                self.halt_reason = None
                self.halt_kind = None
            self._save_meta()

    # ------------------------------------------------------------- positions
    def _correlated(self, sym):
        """True if opening ``sym`` would sit above CORRELATION_VETO_THRESHOLD
        vs any currently open position, measured on the rolling CORR_RETURN_WINDOW
        5m log-returns (causal, live klines). Requires >=10 overlapping returns.

        Fail-closed: any fetch/correlation error refuses the entry, so an outage
        can never silently open a correlated pair."""
        if not self.positions:
            return False
        try:
            cand = fetch_klines(BINANCE_SYMBOLS[sym], "5m", CORR_RETURN_WINDOW + 1)
            cand_ret = np.log(cand["close"]).diff().dropna().tail(CORR_RETURN_WINDOW)
            for other in self.positions:
                o = fetch_klines(BINANCE_SYMBOLS[other], "5m", CORR_RETURN_WINDOW + 1)
                o_ret = np.log(o["close"]).diff().dropna().tail(CORR_RETURN_WINDOW)
                m = min(len(cand_ret), len(o_ret))
                if m < 10:
                    continue
                c = float(cand_ret.tail(m).corr(o_ret.tail(m)))
                if np.isfinite(c) and c > CORRELATION_VETO_THRESHOLD:
                    return True
            return False
        except Exception as e:
            print(f"[tracker] correlation veto error ({sym}): {type(e).__name__} {str(e)[:80]}")
            return True

    def open_position(self, sym, side, entry, daily_atr, sl_mult=None):
        """Open a paper position sized to POSITION_USD notional (100% size).

        Entry is filled with adverse slippage. Refuses to open if:
          * the session is halted (circuit breaker / max drawdown)
          * the symbol is in the 1h regime-flip cooldown
          * MAX_CONCURRENT_POSITIONS positions are already open
          * the candidate is correlated (> threshold) with an open position
        """
        with self._lock:
            if self.halted:
                return None
            if sym in self.positions:
                return None
            if self.in_flip_cooldown(sym):
                return None
            if len(self.positions) >= MAX_CONCURRENT_POSITIONS:
                return None
            if self._correlated(sym):
                print(f"[tracker] correlation veto: skip {sym} entry")
                return None
            entry_px = float(entry) * (1.0 + int(side) * SLIPPAGE_RATE)
            qty = self.position_usd / entry_px
            sl_mult = sl_mult or SL_DAILY_ATR
            atr_band = sl_mult * daily_atr
            sl = entry_px - atr_band if side == 1 else entry_px + atr_band
            target = entry_px + atr_band if side == 1 else entry_px - atr_band
            pos = {
                "symbol": sym, "side": side, "entry": entry_px, "qty": qty,
                "size": self.position_usd, "sl": sl, "target": target,
                "daily_atr": daily_atr, "opened": time.time(),
                "status": "open", "partial_pnl": 0.0,
                "remaining_qty": qty, "remaining_size": self.position_usd,
            }
            self.positions[sym] = pos
            self._upsert_open(pos)
            return pos

    def _unrealized(self, sym, price):
        pos = self.positions.get(sym)
        if not pos:
            return 0.0
        qty = pos.get("remaining_qty", pos["qty"])
        return (price - pos["entry"]) * qty * pos["side"]

    def _target_hit(self, pos, price):
        t = pos.get("target")
        if t is None:
            return False
        return (pos["side"] == 1 and price >= t) or \
               (pos["side"] == -1 and price <= t)

    def active_positions(self, state):
        """List of currently open positions for the frontend.

        Each entry: pair, side (LONG/SHORT), entry, current_price,
        unrealized_pnl (USDT) and stop loss. Unrealized uses the latest
        live close from the engine state, inverted for SHORTs.
        """
        with self._lock:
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
                    "target": pos.get("target"),
                    "size": round(pos.get("remaining_size", pos["size"]), 2),
                    "status": pos.get("status", "open"),
                    "partial_pnl": round(pos.get("partial_pnl", 0.0), 2),
                })
            return rows

    def manage(self, state):
        """Called every tick with the engine state dict (per symbol).

        Exit logic per phase:
          1. STOP LOSS checked FIRST on the bar's low/high. Gaps fill at the
             bar open (conservative); if a bar touches both stop and target,
             the stop is assumed to have been hit first.
          2. FIRST TARGET: 50% partial close when high >= target (LONG) /
             low <= target (SHORT). Profit banked, SL -> entry.
          3. REGIME FLIP: the remaining 50% closes when the daily regime flips.

        Open positions are still managed when the session is halted (the
        breaker only blocks NEW entries).

        Returns (closures, partials):
          closures: (symbol, side, reason, pnl_usd, exit_price) for full closes.
          partials: (symbol, side, pnl_usd, exit_price) for 50% banks.
        """
        with self._lock:
            closures = []
            partials = []
            for sym in list(self.positions.keys()):
                st = state.get(sym)
                if not st or st.get("close") is None:
                    continue
                close_px = float(st["close"])
                open_px = st.get("open")
                high = st.get("high")
                low = st.get("low")
                if open_px is None or high is None or low is None:
                    open_px = high = low = close_px
                else:
                    open_px, high, low = float(open_px), float(high), float(low)
                pos = self.positions[sym]
                reg = st.get("regime")
                side = pos["side"]
                sl = pos["sl"]

                # 1. STOP LOSS first (always checked, even when halted)
                if side == 1:
                    sl_hit = low <= sl
                    sl_fill = min(open_px, sl)
                else:
                    sl_hit = high >= sl
                    sl_fill = max(open_px, sl)
                if sl_hit:
                    reason = "STOP LOSS"
                    pnl = self._close(sym, sl_fill, reason, fill=sl_fill)
                    closures.append((sym, side, reason, pnl, sl_fill))
                    continue

                # 2. FIRST TARGET -> bank 50%, stop to breakeven
                if pos.get("status") == "open":
                    target = pos.get("target")
                    if target is not None:
                        if side == 1:
                            target_hit = high >= target
                        else:
                            target_hit = low <= target
                        if target_hit:
                            pnl = self._partial_close(sym, target, pos)
                            partials.append((sym, side, pnl, target))
                            continue   # runner managed from next bar onwards

                # 3. REGIME FLIP
                flip = (side == 1 and reg == "BEAR") or \
                       (side == -1 and reg == "BULL")
                if flip:
                    reason = "REGIME FLIP"
                    pnl = self._close(sym, close_px, reason)
                    self._flip_cooldown[sym] = time.time()   # 1h no re-entry
                    closures.append((sym, side, reason, pnl, close_px))
            return closures, partials

    def _leg_pnl(self, pos, qty, exit_px):
        """Net P&L of a leg: adverse exit slippage + both-side taker fees."""
        side = pos["side"]
        entry = pos["entry"]
        exit_fill = exit_px * (1.0 - side * SLIPPAGE_RATE)
        gross = (exit_fill - entry) * qty * side
        entry_fee = entry * qty * FEE_RATE
        exit_fee = exit_fill * qty * FEE_RATE
        return gross - entry_fee - exit_fee, exit_fill

    def _partial_close(self, sym, price, pos):
        """Bank profit on 50% of the position and move SL to breakeven."""
        with self._lock:
            half_qty = pos["qty"] / 2.0
            half_size = pos["size"] / 2.0
            pnl, exit_fill = self._leg_pnl(pos, half_qty, float(price))
            pos["remaining_qty"] = half_qty
            pos["remaining_size"] = half_size
            pos["sl"] = pos["entry"]          # trailing stop -> breakeven
            pos["status"] = "partial"
            pos["partial_pnl"] = pnl
            self.realized += pnl
            self._last_pnl = pnl
            now = time.time()
            self._mark_partial(pos, pnl)
            self._insert_trade_row(
                sym, pos["side"], pos["entry"], exit_fill, pnl, "TARGET 50%",
                now, True, pnl, pnl)
            self.conn.commit()
            self.closed.append({
                "symbol": sym, "side": pos["side"], "entry": pos["entry"],
                "exit": exit_fill, "pnl_usd": pnl, "reason": "TARGET 50%",
                "closed": now, "partial": True, "partial_pnl": pnl,
                "total_pnl": pnl,
            })
            return pnl

    def _close(self, sym, price, reason, fill=None):
        """Close the remaining leg of a position and realise its P&L."""
        with self._lock:
            pos = self.positions.get(sym)
            if not pos:
                return 0.0
            fill_px = float(fill if fill is not None else price)
            qty = pos.get("remaining_qty", pos["qty"])
            pnl, exit_fill = self._leg_pnl(pos, qty, fill_px)
            self.positions.pop(sym)
            self.realized += pnl
            self._last_pnl = pnl
            now = time.time()
            self._mark_closed(pos, exit_fill, reason, pnl)
            partial_pnl = float(pos.get("partial_pnl", 0.0) or 0.0)
            total_pnl = pnl + partial_pnl
            self._insert_trade_row(
                sym, pos["side"], pos["entry"], exit_fill, pnl, reason,
                now, False, partial_pnl, total_pnl)
            self.conn.commit()
            self.closed.append({
                "symbol": sym, "side": pos["side"],
                "entry": pos["entry"], "exit": exit_fill,
                "pnl_usd": pnl, "reason": reason,
                "closed": now,
                "partial": False,
                "partial_pnl": partial_pnl,
                "total_pnl": total_pnl,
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
        with self._lock:
            eq = self.equity(state)
            self._sync_day(eq)
            full = [t for t in self.closed if not t.get("partial")]
            trades = len(full)
            wins = sum(1 for t in full if t.get("total_pnl", t["pnl_usd"]) > 0)
            losses = trades - wins
            open_pnl = eq - self.start_balance - self.realized
            daily_pnl = eq - self.day_start_equity
            self.peak_equity = max(self.peak_equity, eq)
            daily_pct = daily_pnl / self.start_balance if self.start_balance else 0.0
            dd_pct = (eq / self.peak_equity - 1.0) if self.peak_equity else 0.0

            # circuit breakers (Phase 14.2): -$50 daily P&L, -5% daily, -15% max DD
            if not self.halted:
                if daily_pnl <= CIRCUIT_BREAKER:
                    self.halted = True
                    self.halt_kind = "daily"
                    self.halt_reason = f"daily P&L circuit breaker (${daily_pnl:.2f} <= ${CIRCUIT_BREAKER:.0f})"
                elif daily_pct <= DAILY_HALT_PCT:
                    self.halted = True
                    self.halt_kind = "daily"
                    self.halt_reason = (f"daily drawdown halt ({daily_pct * 100:.2f}% "
                                        f"<= {DAILY_HALT_PCT * 100:.0f}% of starting equity)")
                elif dd_pct <= MAX_DD_HALT_PCT:
                    self.halted = True
                    self.halt_kind = "max_dd"
                    self.halt_reason = (f"max drawdown halt (dd {dd_pct * 100:.2f}% "
                                        f"<= {MAX_DD_HALT_PCT * 100:.0f}%) - manual restart required")
            self._save_meta()
            return {
                "start_balance": self.start_balance,
                "equity": round(eq, 2),
                "realized": round(self.realized, 2),
                "open_pnl": round(open_pnl, 2),
                "daily_pnl": round(daily_pnl, 2),
                "daily_pnl_pct": round(daily_pct * 100, 2),
                "max_drawdown_pct": round(dd_pct * 100, 2),
                "peak_equity": round(self.peak_equity, 2),
                "trades_taken": trades,
                "wins": wins,
                "losses": losses,
                "win_rate_pct": round(wins / trades * 100.0, 1) if trades else 0.0,
                "open_positions": len(self.positions),
                "halted": self.halted,
                "halt_reason": self.halt_reason,
                "day": self.day,
            }
