"""Paper tracker accounting, lifecycle, and persistence tests (no network)."""

import threading

import pandas as pd
import pytest

from web.core import tracker as tracker_mod
from web.core.tracker import PaperTracker

SLIP = tracker_mod.SLIPPAGE_RATE
FEE = tracker_mod.FEE_RATE


def _state(price, regime="BULL", stale=False, open_=None, high=None,
           low=None, **kw):
    st = {
        "close": price,
        "current_price": price,
        "open": price if open_ is None else open_,
        "high": price if high is None else high,
        "low": price if low is None else low,
        "regime": regime,
        "stale": stale,
    }
    st.update(kw)
    return {"SOL": st}


def _new_tracker(tmp_path, **kw):
    return PaperTracker(db_path=str(tmp_path / "paper.db"), **kw)


def _expected_leg_pnl(entry, qty, exit_px, side=1):
    exit_fill = exit_px * (1.0 - side * SLIP)
    gross = (exit_fill - entry) * qty * side
    fees = entry * qty * FEE + exit_fill * qty * FEE
    return gross - fees


def _ret_series(values, start="2026-01-01"):
    idx = pd.date_range(start, periods=len(values), freq="5min", tz="UTC")
    return pd.Series(values, index=idx, dtype=float)


_BASE_RETURNS = _ret_series([0.01, -0.01] * 10)


def test_open_applies_entry_slippage_and_high_vol_sl_mult(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=2.0)
    assert pos["entry"] == pytest.approx(100.0 * (1 + SLIP))
    assert pos["sl"] == pytest.approx(pos["entry"] - 2.0 * 2.0)
    assert pos["target"] == pytest.approx(pos["entry"] + 2.0 * 2.0)


def test_stop_fills_at_current_price_and_charges_both_side_costs(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    entry, qty = pos["entry"], pos["qty"]
    # Historical OHLC is far below/above; only current_price drives live exits.
    # Fill is at the live current_price, never a historical bar open/high/low.
    closures, partials = t.manage(_state(90.0, open_=140.0, high=141.0, low=89.0))
    assert partials == []
    assert len(closures) == 1
    sym, side, reason, pnl, exit_px = closures[0]
    assert (sym, side, reason) == ("SOL", 1, "STOP LOSS")
    assert exit_px == pytest.approx(90.0)
    assert pnl == pytest.approx(_expected_leg_pnl(entry, qty, 90.0))
    assert t.realized == pytest.approx(pnl)
    assert "SOL" not in t.positions
    # entry fee and exit fee are both charged (strictly less than gross minus one fee)
    gross = (90.0 * (1 - SLIP) - entry) * qty
    assert pnl < gross - FEE * qty * 90.0


def test_historical_bar_wick_does_not_trigger_live_tick_stop(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    sl = pos["sl"]
    # Old closed-bar low pierces the stop, but fresh current_price is above it.
    closures, partials = t.manage(
        _state(99.0, open_=100.0, high=101.0, low=sl - 1.0))
    assert closures == [] and partials == []
    assert "SOL" in t.positions
    # A fresh live price at/under the stop closes at current_price.
    closures, _ = t.manage(_state(sl - 1.0, open_=100.0, high=101.0, low=sl - 2.0))
    assert len(closures) == 1
    _, _, reason, _, exit_px = closures[0]
    assert reason == "STOP LOSS"
    assert exit_px == pytest.approx(sl - 1.0)


def test_historical_ohlc_does_not_trigger_target_or_stop(tmp_path):
    t = _new_tracker(tmp_path)
    t.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    # Single historical bar spans both stop and target, but current_price is mid.
    closures, partials = t.manage(
        _state(100.0, open_=100.0, high=120.0, low=80.0))
    assert closures == [] and partials == []
    assert "SOL" in t.positions
    assert t.positions["SOL"]["status"] == "open"


def test_stale_snapshot_never_manages_positions(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    closures, partials = t.manage(_state(pos["sl"] - 5.0, stale=True))
    assert closures == [] and partials == []
    assert "SOL" in t.positions
    assert t.active_positions(_state(99.0, stale=True)) == []


def test_partial_then_runner_and_realized_accounting(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    entry, qty, target = pos["entry"], pos["qty"], pos["target"]
    assert target > entry

    # current_price crosses target -> bank 50% at current_price, SL to breakeven
    px_partial = target + 1.0
    closures, partials = t.manage(_state(px_partial, open_=101.0,
                                         high=target + 2.0, low=100.5))
    assert closures == [] and len(partials) == 1
    _, _, partial_pnl, partial_px = partials[0]
    assert partial_px == pytest.approx(px_partial)
    assert partial_pnl == pytest.approx(
        _expected_leg_pnl(entry, qty / 2.0, px_partial))
    assert t.positions["SOL"]["status"] == "partial"
    assert t.positions["SOL"]["sl"] == pytest.approx(entry)
    assert t.positions["SOL"]["remaining_qty"] == pytest.approx(qty / 2.0)

    # runner stops at breakeven on the next fresh tick
    closures, partials = t.manage(_state(99.0, open_=entry,
                                         high=entry + 1.0, low=entry - 1.0))
    assert partials == [] and len(closures) == 1
    _, _, reason, final_pnl, exit_px = closures[0]
    assert reason == "STOP LOSS"
    assert final_pnl == pytest.approx(
        _expected_leg_pnl(entry, qty / 2.0, exit_px))
    total = partial_pnl + final_pnl
    m = t.metrics({})
    assert m["realized"] == pytest.approx(total, abs=0.01)
    assert m["trades_taken"] == 1
    assert m["wins"] == (1 if total > 0 else 0)
    assert len(t.closed) == 2


def test_persistence_restores_partial_position_history_and_realized(tmp_path):
    t1 = _new_tracker(tmp_path)
    pos = t1.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    target = pos["target"]
    px_partial = target + 1.0
    _, partials = t1.manage(_state(px_partial, open_=101.0,
                                   high=target + 2.0, low=100.5))
    partial_pnl = partials[0][2]

    # restart: partial position, its banked P&L and history must survive
    t2 = _new_tracker(tmp_path)
    assert "SOL" in t2.positions
    assert t2.positions["SOL"]["status"] == "partial"
    assert t2.realized == pytest.approx(partial_pnl)
    assert len(t2.closed) == 1 and t2.closed[0]["partial"] is True

    # raise peak equity via mark-to-market, close runner, restart again
    t2.metrics(_state(150.0, open_=150.0, high=150.0, low=150.0))
    peak = t2.peak_equity
    entry = t2.positions["SOL"]["entry"]
    closures, _ = t2.manage(_state(99.0, open_=entry,
                                   high=entry + 1.0, low=entry - 1.0))
    final_pnl = closures[0][3]

    t3 = _new_tracker(tmp_path)
    assert "SOL" not in t3.positions
    assert len(t3.closed) == 2
    assert t3.realized == pytest.approx(partial_pnl + final_pnl)
    assert t3.peak_equity == pytest.approx(peak)
    m = t3.metrics({})
    assert m["equity"] == pytest.approx(t3.start_balance + partial_pnl + final_pnl, abs=0.01)
    assert m["trades_taken"] == 1


def test_daily_pnl_is_utc_day_scoped_and_daily_halt_resets(tmp_path):
    t = _new_tracker(tmp_path, start_balance=10_000.0, position_usd=10_000.0)
    t.open_position("SOL", 1, 100.0, 1.0, sl_mult=1.0)
    # tick down to 95 -> loss > $50 triggers the daily circuit breaker
    closures, _ = t.manage(_state(95.0, open_=95.0, high=96.0, low=94.0))
    assert len(closures) == 1
    m = t.metrics({})
    assert m["daily_pnl"] < -50
    assert m["halted"] is True
    assert "circuit breaker" in m["halt_reason"]
    assert t.open_position("SOL", 1, 100.0, 1.0) is None  # blocked while halted

    # next UTC day: day-start equity rolls, daily P&L resets to 0, halt clears
    t.day = "2000-01-01"
    m2 = t.metrics({})
    assert m2["daily_pnl"] == pytest.approx(0.0, abs=0.01)
    assert m2["halted"] is False
    assert t.open_position("SOL", 1, 100.0, 1.0) is not None


def test_max_drawdown_halt_does_not_auto_reset_and_halted_still_manages(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    t.halted = True
    t.halt_kind = "max_dd"
    t.halt_reason = "max drawdown halt"
    sl = pos["sl"]
    closures, _ = t.manage(_state(sl - 1.0, open_=sl - 1.0,
                                  high=sl + 1.0, low=sl - 2.0))
    assert len(closures) == 1
    assert closures[0][2] == "STOP LOSS"
    t.day = "2000-01-01"
    m = t.metrics({})
    assert m["halted"] is True
    assert t.halt_kind == "max_dd"


def test_entry_bar_claim_is_deduped_per_bar_and_direction(tmp_path):
    t = _new_tracker(tmp_path)
    bar = 1_700_000_100
    assert t.claim_entry_bar("SOL", 1, bar) is True
    assert t.claim_entry_bar("SOL", 1, bar) is False
    assert t.claim_entry_bar("SOL", -1, bar) is True
    assert t.claim_entry_bar("SOL", 1, bar + 300) is True
    assert t.claim_entry_bar("SOL", 1, None) is False
    assert t.claim_entry_bar("SOL", 0, bar + 600) is False


def test_correlation_alignment_uses_timestamps_not_row_order():
    a = _BASE_RETURNS
    b = a.copy()
    shuffled = b.sample(frac=1.0, random_state=0)
    assert PaperTracker._aligned_corr(a, shuffled) == pytest.approx(1.0)
    # Disjoint timestamps -> no overlapping observations -> None
    disjoint = _ret_series([0.01, -0.01] * 10, start="2026-02-01")
    assert PaperTracker._aligned_corr(a, disjoint) is None
    # Fewer than 10 overlapping returns -> None
    assert PaperTracker._aligned_corr(a.iloc[:9], b.iloc[:9]) is None


def test_correlation_veto_is_side_aware():
    a = _BASE_RETURNS
    pos_returns = {"SOL": a, "XRP": a.copy()}
    # Same-direction correlated exposure -> veto
    assert PaperTracker._correlation_veto("SOL", 1, {"XRP": 1}, pos_returns) is True
    assert PaperTracker._correlation_veto("SOL", -1, {"XRP": -1}, pos_returns) is True
    # Opposite-side positively correlated -> offsetting -> allowed
    assert PaperTracker._correlation_veto("SOL", 1, {"XRP": -1}, pos_returns) is False
    assert PaperTracker._correlation_veto("SOL", -1, {"XRP": 1}, pos_returns) is False
    # Opposite-side negatively correlated -> same risk direction -> veto
    neg_returns = {"SOL": a, "XRP": -a}
    assert PaperTracker._correlation_veto("SOL", 1, {"XRP": -1}, neg_returns) is True
    assert PaperTracker._correlation_veto("SOL", -1, {"XRP": 1}, neg_returns) is True
    # Missing returns fail open (no veto); fetch errors fail closed upstream
    assert PaperTracker._correlation_veto("SOL", 1, {"XRP": 1}, {}) is False


def test_open_position_fetches_correlation_outside_lock_and_vetoes(tmp_path):
    t = _new_tracker(tmp_path)
    assert t.open_position("SOL", 1, 100.0, 2.0) is not None
    returns_by_sym = {"SOL": _BASE_RETURNS, "XRP": _BASE_RETURNS.copy()}
    lock_was_free = []

    def fake_fetch(sym, window=None):
        got = []

        def probe():
            ok = t._lock.acquire(blocking=False)
            got.append(ok)
            if ok:
                t._lock.release()

        th = threading.Thread(target=probe)
        th.start()
        th.join(2.0)
        lock_was_free.append(got == [True])
        return returns_by_sym[sym]

    t._fetch_log_returns = fake_fetch

    # Positive correlation with an existing LONG -> same-direction veto
    assert t.open_position("XRP", 1, 50.0, 1.0) is None
    assert "XRP" not in t.positions
    assert lock_was_free and all(lock_was_free)

    # Negative correlation with an existing LONG -> offsetting -> allowed
    returns_by_sym["XRP"] = -_BASE_RETURNS
    pos = t.open_position("XRP", 1, 50.0, 1.0)
    assert pos is not None
    assert set(t.positions) == {"SOL", "XRP"}
    assert all(lock_was_free)


def test_partial_runner_trailing_stop_updates_and_persists(tmp_path):
    t1 = _new_tracker(tmp_path)
    pos = t1.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    entry, qty, target = pos["entry"], pos["qty"], pos["target"]
    assert pos["trail_extreme"] == pytest.approx(entry)
    assert pos["sl_mult"] == pytest.approx(1.5)

    # Scale out 50% at target+0.5; runner stop moves to breakeven.
    _, partials = t1.manage(_state(target + 0.5))
    assert len(partials) == 1
    p1 = t1.positions["SOL"]
    assert p1["status"] == "partial"
    assert p1["sl"] == pytest.approx(entry)
    assert p1["trail_extreme"] == pytest.approx(target + 0.5)

    # New high > 2x ATR favorable excursion activates the 2x ATR trail.
    _, partials = t1.manage(_state(entry + 5.0))
    assert partials == []
    p1 = t1.positions["SOL"]
    assert p1["trail_extreme"] == pytest.approx(entry + 5.0)
    assert p1["sl"] == pytest.approx(entry + 1.0)

    # A lower tick never loosens the stop or rewinds the extreme.
    _, partials = t1.manage(_state(entry + 4.2))
    p1 = t1.positions["SOL"]
    assert p1["trail_extreme"] == pytest.approx(entry + 5.0)
    assert p1["sl"] == pytest.approx(entry + 1.0)

    # Restart: partial status, remaining qty and trailing state survive.
    t2 = _new_tracker(tmp_path)
    p2 = t2.positions["SOL"]
    assert p2["status"] == "partial"
    assert p2["remaining_qty"] == pytest.approx(qty / 2.0)
    assert p2["trail_extreme"] == pytest.approx(entry + 5.0)
    assert p2["sl"] == pytest.approx(entry + 1.0)
    assert p2["sl_mult"] == pytest.approx(1.5)

    # Fresh price under the persisted trailing stop closes the runner there.
    closures, _ = t2.manage(_state(entry + 0.5))
    assert len(closures) == 1
    assert closures[0][2] == "STOP LOSS"


def test_open_position_fails_closed_when_correlation_fetch_errors(tmp_path):
    t = _new_tracker(tmp_path)
    assert t.open_position("SOL", 1, 100.0, 2.0) is not None

    def boom(sym, window=None):
        raise RuntimeError("network down")

    t._fetch_log_returns = boom
    assert t.open_position("XRP", 1, 50.0, 1.0) is None
    assert "XRP" not in t.positions
