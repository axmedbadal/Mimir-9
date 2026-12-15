"""MIMIR-9: SQLite tracking DB. Persists every trade with its full feature snapshot,
signal id, council votes and outcome so accuracy analytics are reproducible."""

import os
import sys
import sqlite3
import json

import os.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import settings

SCHEMA = """
CREATE TABLE IF NOT EXISTS trades (
    signal_id       TEXT PRIMARY KEY,
    symbol          TEXT,
    side            INTEGER,
    entry_time      TEXT,
    exit_time       TEXT,
    entry_price     REAL,
    exit_price      REAL,
    pnl_pct         REAL,
    pnl_usd         REAL,
    r_multiple      REAL,
    hold_candles    INTEGER,
    exit_reason     TEXT,
    entry_regime    TEXT,
    council_score   REAL,
    ml_prob         REAL,
    features_json   TEXT,
    created_at      TEXT
);
"""


class Tracker:
    def __init__(self, db_path=settings.DB_PATH):
        db_path = os.fspath(db_path)
        if db_path != ":memory:":
            os.makedirs(os.path.dirname(os.path.abspath(db_path)), exist_ok=True)
        self.db_path = db_path
        self.conn = sqlite3.connect(db_path)
        self.conn.execute(SCHEMA)
        self.conn.commit()

    def insert_trade(self, t):
        self.conn.execute(
            """INSERT OR REPLACE INTO trades VALUES
               (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,datetime('now'))""",
            (t.signal_id, t.symbol, t.side,
             str(t.entry_time), str(t.exit_time),
             t.entry_price, t.exit_price, t.pnl_pct, t.pnl_usd,
             t.r_multiple, t.hold_candles, t.exit_reason,
             t.entry_regime, t.council_score, t.ml_prob,
             t.entry_features_json))
        self.conn.commit()

    @staticmethod
    def _row_to_dict(r):
        return {
            "signal_id": r[0], "symbol": r[1], "side": r[2],
            "entry_time": r[3], "exit_time": r[4],
            "entry_price": r[5], "exit_price": r[6],
            "pnl_pct": r[7], "pnl_usd": r[8], "r_multiple": r[9],
            "hold_candles": r[10], "exit_reason": r[11],
            "entry_regime": r[12], "council_score": r[13],
            "ml_prob": r[14], "features": json.loads(r[15]) if r[15] else None,
        }

    def load_all(self):
        cur = self.conn.execute("SELECT * FROM trades ORDER BY entry_time")
        return [self._row_to_dict(r) for r in cur.fetchall()]

    def count(self):
        return self.conn.execute("SELECT COUNT(*) FROM trades").fetchone()[0]

    def close(self):
        self.conn.close()