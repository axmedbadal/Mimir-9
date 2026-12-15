"""Paper tracker accounting, lifecycle, and persistence tests (no network)."""

import pytest

from web.core import tracker as tracker_mod
from web.core.tracker import PaperTracker

SLIP = tracker_mod.SLIPPAGE_RATE
FEE = tracker_mod.FEE_RATE


def _state(close, open_=None, high=None, low=None, regime="BULL"):
    return {"SOL": {
        "close": close,
        "open": close if open_ is None else open_,
        "high": close if high is None else high,
        "low": close if low is None else low,
        "regime": regime,
    }}


def _new_tracker(tmp_path, **kw):
    return PaperTracker(db_path=str(tmp_path / "paper.db"), **kw)


def _expected_leg_pnl(entry, qty, exit_px, side=1):
    exit_fill = exit_px * (1.0 - side * SLIP)
    gross = (exit_fill - entry) * qty * side
    fees = entry * qty * FEE + exit_fill * qty * FEE
    return gross - fees


def test_open_applies_entry_slippage_and_high_vol_sl_mult(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=2.0)
    assert pos["entry"] == pytest.approx(100.0 * (1 + SLIP))
    assert pos["sl"] == pytest.approx(pos["entry"] - 2.0 * 2.0)
    assert pos["target"] == pytest.approx(pos["entry"] + 2.0 * 2.0)


def test_stop_gap_fill_and_both_side_costs(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    entry, qty = pos["entry"], pos["qty"]
    # bar opens at 90, far below the stop near 97 -> fills at the gap open
    closures, partials = t.manage(_state(90.0, open_=90.0, high=91.0, low=89.0))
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


def test_intrabar_wick_triggers_stop_even_if_close_recovers(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    sl = pos["sl"]
    # close is above the stop but the wick traded through it -> fill at stop
    closures, _ = t.manage(_state(99.0, open_=100.0, high=101.0, low=sl - 1.0))
    assert len(closures) == 1
    _, _, reason, _, exit_px = closures[0]
    assert reason == "STOP LOSS"
    assert exit_px == pytest.approx(sl)


def test_stop_checked_before_target_on_same_bar(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    # single bar spans both the stop and the target -> conservative: stop first
    closures, partials = t.manage(_state(100.0, open_=100.0, high=120.0, low=80.0))
    assert partials == []
    assert len(closures) == 1
    assert closures[0][2] == "STOP LOSS"
    assert "SOL" not in t.positions


def test_partial_then_runner_and_realized_accounting(tmp_path):
    t = _new_tracker(tmp_path)
    pos = t.open_position("SOL", 1, 100.0, 2.0, sl_mult=1.5)
    entry, qty, target = pos["entry"], pos["qty"], pos["target"]

    # target touched -> bank 50%, SL to breakeven
    closures, partials = t.manage(_state(104.0, open_=101.0, high=target + 1.0, low=100.5))
    assert closures == [] and len(partials) == 1
    _, _, partial_pnl, partial_px = partials[0]
    assert partial_px == pytest.approx(target)
    assert partial_pnl == pytest.approx(_expected_leg_pnl(entry, qty / 2.0, target))
    assert t.positions["SOL"]["status"] == "partial"
    assert t.positions["SOL"]["sl"] == pytest.approx(entry)
    assert t.positions["SOL"]["remaining_qty"] == pytest.approx(qty / 2.0)

    # runner stopped at breakeven on next bar
    closures, partials = t.manage(_state(99.0, open_=entry, high=entry + 1.0, low=entry - 1.0))
    assert partials == [] and len(closures) == 1
    _, _, reason, final_pnl, exit_px = closures[0]
    assert reason == "STOP LOSS"
    assert final_pnl == pytest.approx(_expected_leg_pnl(entry, qty / 2.0, exit_px))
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
    _, partials = t1.manage(_state(104.0, open_=101.0, high=target + 1.0, low=100.5))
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
    closures, _ = t2.manage(_state(99.0, open_=entry, high=entry + 1.0, low=entry - 1.0))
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
    pos = t.open_position("SOL", 1, 100.0, 1.0, sl_mult=1.0)
    # gap down loss > $50 triggers the daily circuit breaker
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
    closures, _ = t.manage(_state(sl - 1.0, open_=100.0, high=101.0, low=sl - 2.0))
    assert len(closures) == 1
    assert closures[0][2] == "STOP LOSS"
    t.day = "2000-01-01"
    m = t.metrics({})
    assert m["halted"] is True
    assert t.halt_kind == "max_dd"
