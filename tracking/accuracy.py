"""MIMIR-9: Accuracy analytics engine. Every number is computed from recorded trade
outcomes (directional accuracy = realized P&L sign, R-multiples, etc). No padding."""

import numpy as np
import pandas as pd

from config import settings


def _get(t, key):
    return t.get(key) if isinstance(t, dict) else getattr(t, key, None)


def to_df(trades):
    return pd.DataFrame([{
        "pnl_pct": _get(t, "pnl_pct"), "pnl_usd": _get(t, "pnl_usd"),
        "r_multiple": _get(t, "r_multiple"), "side": _get(t, "side"),
        "symbol": _get(t, "symbol"), "held": _get(t, "hold_candles"),
        "council_score": _get(t, "council_score"), "ml_prob": _get(t, "ml_prob"),
        "entry_regime": _get(t, "entry_regime"),
    } for t in trades])


def _directional_accuracy(pnl):
    g = pnl.dropna()
    if len(g) == 0:
        return 0.0
    return float((g > 0).mean() * 100.0)


def rolling_accuracy(pnl, window):
    """Rolling win-rate over the last `window` closed signals (only full windows)."""
    got = {}
    pnl = pnl.dropna().reset_index(drop=True)
    for w in window:
        if len(pnl) >= w:
            win = float((pnl.iloc[-w:] > 0).mean() * 100.0)
            got[w] = round(win, 2)
        else:
            got[w] = None
    return got


def _r_multiple_series(r):
    arr = np.asarray(r, dtype=float)
    return arr[np.isfinite(arr)]


def profit_factor(pnl_usd):
    g = pnl_usd.dropna()
    gross_profit = float(g[g > 0].sum())
    gross_loss = float(g[g < 0].sum())
    if gross_loss == 0:
        return float("inf") if gross_profit > 0 else 0.0
    return gross_profit / abs(gross_loss)


def sqn(r_multiples):
    r = _r_multiple_series(r_multiples)
    if len(r) < 2:
        return 0.0
    std = r.std(ddof=1)
    if std == 0:
        return 0.0
    return (r.mean() / std) * np.sqrt(len(r))


def accuracy_by_council(df):
    """Directional accuracy among UNANIMOUS vs SPLIT council decisions.
    Only rows with non-null council_score are considered. If none exist, returns None."""
    if "council_score" not in df.columns or df["council_score"].isna().all():
        return None
    d = df.dropna(subset=["council_score"])
    unanimous = d[d["council_score"] == 1.0]
    split = d[d["council_score"] < 1.0]
    return {
        "unanimous": round(_directional_accuracy(unanimous["pnl_pct"]), 2) if len(unanimous) else None,
        "unanimous_n": len(unanimous),
        "split": round(_directional_accuracy(split["pnl_pct"]), 2) if len(split) else None,
        "split_n": len(split),
    }


def compute_accuracy(trades, windows=(50, 100)):
    df = to_df(trades)
    if df.empty:
        return {
            "n_trades": 0, "overall_acc_pct": 0.0, "rolling": {w: None for w in windows},
            "profit_factor": 0.0, "SQN": 0.0, "avg_pnl_pct": 0.0,
            "win_rate_pct": 0.0, "by_council": None, "cumulative_pnl_pct": 0.0,
            "max_dd_pct": 0.0,
        }
    equity = settings.INITIAL_CAPITAL + df["pnl_usd"].fillna(0.0).cumsum()
    peak = equity.cummax().clip(lower=settings.INITIAL_CAPITAL)
    dd = ((equity - peak) / peak).min() * 100.0 if len(equity) else 0.0
    return {
        "n_trades": len(df),
        "overall_acc_pct": round(_directional_accuracy(df["pnl_usd"]), 2),
        "rolling": rolling_accuracy(df["pnl_usd"], windows),
        "profit_factor": round(profit_factor(df["pnl_usd"]), 3),
        "SQN": round(float(sqn(df["r_multiple"])), 2),
        "avg_pnl_pct": round(float(df["pnl_pct"].mean()), 3),
        "win_rate_pct": round(_directional_accuracy(df["pnl_usd"]), 2),
        "by_council": accuracy_by_council(df),
        "cumulative_pnl_pct": round(float(df["pnl_usd"].sum()) / settings.INITIAL_CAPITAL * 100.0, 2),
        "max_dd_pct": round(float(dd), 2),
    }


def last_trades_table(trades, n=20, console=None):
    from rich.table import Table
    t = Table(title=f"Last {min(n, len(trades))} closed trades")
    for col in ("Time", "Sym", "Side", "Entry", "Exit", "P&L%", "CouncilScore", "MLProb", "Hold", "Reason"):
        t.add_column(col)
    for tr in sorted(trades, key=lambda x: x.exit_time)[-n:]:
        cs = "n/a" if tr.council_score is None else f"{tr.council_score:.2f}"
        mp = "n/a" if tr.ml_prob is None else f"{tr.ml_prob:.2f}"
        t.add_row(str(tr.entry_time)[:16], tr.symbol.split("/")[0],
                  "LONG" if tr.side == 1 else "SHORT",
                  f"{tr.entry_price:.2f}", f"{tr.exit_price:.2f}",
                  f"{tr.pnl_pct:+.2f}", str(cs), str(mp),
                  str(tr.hold_candles), tr.exit_reason)
    (console or __import__("rich.console", fromlist=["Console"]).Console()).print(t)