"""Standalone Phase 12 paper trader tests (SIM mode, no network)."""

import time

import numpy as np
import pandas as pd
import pytest

from config import settings
import paper_trader as pt


@pytest.fixture
def sim_trader(monkeypatch):
    monkeypatch.setattr(settings, "BINANCE_TESTNET_API_KEY", "")
    monkeypatch.setattr(settings, "BINANCE_TESTNET_SECRET", "")
    return pt.PaperTrader(symbols=["SOL/USDT"], position_usd=10.0)


def _scan_obj(**kw):
    base = {
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
        "current_price": 100.0, "rsi": 30.0, "ema20": 100.0,
        "bar_open_time": 1_700_000_100,
    }
    base.update(kw)
    return base


def _make_fresh(t, sym, **kw):
    t.scan[sym] = _scan_obj(**kw)
    t._scan_stale[sym] = False
    t._last_market_data_at[sym] = time.time()
    return t.scan[sym]


def test_trigger_accepts_wick_touch_and_uses_shared_rules(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.regimes = {sym: pt.BULL}
    t._daily_stale = {sym: False}
    t._rsi_long = {sym: 35}
    t._rsi_short = {sym: 65}
    # close above EMA20 but wick pierced EMA20 -> phase 11 touch semantics LONG
    _make_fresh(t, sym, open=100.0, high=101.0, low=99.5, close=100.5,
                current_price=100.5, rsi=30.0, ema20=100.0)
    side, msg = t._trigger(sym)
    assert side == 1 and "LONG" in msg
    # no touch -> no signal
    t.scan[sym]["low"] = 100.2
    assert t._trigger(sym)[0] == 0

    # BEAR short with wick touch above EMA20
    t.regimes[sym] = pt.BEAR
    t.scan[sym].update({"open": 100.0, "high": 100.5, "low": 99.0, "close": 99.8,
                        "current_price": 99.8, "rsi": 70.0, "ema20": 100.0})
    side, msg = t._trigger(sym)
    assert side == -1 and "SHORT" in msg


def test_trigger_blocks_stale_market_data(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.regimes = {sym: pt.BULL}
    t._daily_stale = {sym: False}
    _make_fresh(t, sym, low=99.5, rsi=30.0, ema20=100.0)
    t._scan_stale[sym] = True
    assert t._trigger(sym)[0] == 0
    # fresh flag but timestamp older than the staleness threshold -> blocked
    t._scan_stale[sym] = False
    t._last_market_data_at[sym] = time.time() - 3600
    assert t._trigger(sym)[0] == 0


def test_open_uses_high_vol_sl_mult_and_sim_slippage(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.scan = {sym: _scan_obj(high=101.0, low=99.0, current_price=100.0)}
    t.daily_atr = {sym: 2.0}
    t._sl_mult = {sym: 2.0}   # high-vol mode
    t._open(sym, 1)
    pos = t.positions[sym]
    assert pos["entry"] == pytest.approx(100.0 * (1 + settings.PAPER_SLIPPAGE_RATE))
    assert pos["sl"] == pytest.approx(pos["entry"] - 2.0 * 2.0)


def test_close_charges_both_side_fees_and_slippage_in_sim(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    entry = 100.0
    qty = 0.1
    t.positions[sym] = {"side": 1, "qty": qty, "entry": entry, "sl": 97.0,
                        "daily_atr": 2.0, "ts": "00:00:00",
                        "order_id": None, "sl_order_id": None}
    t.scan[sym] = _scan_obj(open=110.0, high=110.0, low=109.0, close=110.0,
                            current_price=110.0)
    t._close(sym, "test")
    assert sym not in t.positions
    exit_fill = 110.0 * (1 - settings.PAPER_SLIPPAGE_RATE)
    expected = ((exit_fill - entry) * qty
                - entry * qty * settings.FEE_RATE
                - exit_fill * qty * settings.FEE_RATE)
    assert t._realized == pytest.approx(expected)


def test_live_close_failure_keeps_position_tracked(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.live = True
    t.order_symbol = {sym: "SOL/USDT:USDT"}

    class FailingExchange:
        def create_order(self, *a, **kw):
            raise RuntimeError("network down")
        def cancel_order(self, *a, **kw):
            return None

    t.ex = FailingExchange()
    t.positions[sym] = {"side": 1, "qty": 0.1, "entry": 100.0, "sl": 97.0,
                        "daily_atr": 2.0, "ts": "00:00:00",
                        "order_id": "1", "sl_order_id": "2"}
    t.scan[sym] = _scan_obj(open=110.0, high=110.0, low=109.0, close=110.0,
                            current_price=110.0)
    t._close(sym, "test")
    assert sym in t.positions
    assert t._realized == 0.0


def test_live_open_sl_failure_emergency_closes(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.live = True
    t.order_symbol = {sym: "SOL/USDT:USDT"}
    t.scan = {sym: _scan_obj(current_price=100.0)}
    t.daily_atr = {sym: 2.0}

    class FakeExchange:
        def __init__(self):
            self.calls = []
        def amount_to_precision(self, symbol, qty):
            return str(qty)
        def create_market_order(self, symbol, side, qty):
            self.calls.append(("market", side, qty))
            return {"id": "entry-1", "average": 100.0}
        def create_order(self, symbol, typ, side, qty, price=None, params=None):
            self.calls.append((typ, side, qty, params))
            if typ == "STOP_MARKET":
                raise RuntimeError("SL rejected")
            return {"id": "close-1"}

    t.ex = FakeExchange()
    t._open(sym, 1)
    # entry filled, SL rejected, emergency reduceOnly market close placed -> flat
    assert sym not in t.positions
    types = [c[0] for c in t.ex.calls]
    assert "STOP_MARKET" in types and "MARKET" in types


def test_check_sl_uses_current_price_only_and_skips_stale(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.positions[sym] = {"side": 1, "qty": 0.1, "entry": 100.0, "sl": 97.0,
                        "daily_atr": 2.0, "ts": "00:00:00",
                        "order_id": None, "sl_order_id": None}
    # Historical closed-bar low pierces SL, but current_price is above SL.
    _make_fresh(t, sym, open=100.0, high=101.0, low=90.0, close=99.0,
                current_price=99.0, bar_open_time=1_700_000_100)
    t._check_sl(sym)
    assert sym in t.positions

    # Stale flag blocks exits even when current_price is below SL.
    t.scan[sym]["current_price"] = 95.0
    t._scan_stale[sym] = True
    t._check_sl(sym)
    assert sym in t.positions

    # Fresh current_price below SL closes at that live price.
    t._scan_stale[sym] = False
    t._last_market_data_at[sym] = time.time()
    t._check_sl(sym)
    assert sym not in t.positions
    expected = ((95.0 * (1 - settings.PAPER_SLIPPAGE_RATE) - 100.0) * 0.1
                - 100.0 * 0.1 * settings.FEE_RATE
                - 95.0 * (1 - settings.PAPER_SLIPPAGE_RATE) * 0.1
                * settings.FEE_RATE)
    assert t._realized == pytest.approx(expected)
    assert t.positions == {}


def test_claim_entry_bar_dedupes_per_bar_and_direction(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    assert t._claim_entry_bar(sym, 1, 1000) is True
    assert t._claim_entry_bar(sym, 1, 1000) is False
    assert t._claim_entry_bar(sym, -1, 1000) is True
    assert t._claim_entry_bar(sym, 1, 1300) is True
    assert t._claim_entry_bar(sym, 1, None) is False


def test_scan_5m_uses_closed_bars_and_exposes_current_price(sim_trader,
                                                           monkeypatch):
    t = sim_trader
    sym = "SOL/USDT"
    now = time.time()
    slot = int(now // 300) * 300
    last_closed_open = slot - 300
    n = 60
    deltas = np.tile([-0.3, -0.3, -0.3, -0.3, 0.1], 12)
    closes = 100.0 + np.cumsum(deltas)
    idx = pd.to_datetime(
        [last_closed_open - 300 * (n - 1 - i) for i in range(n)] + [slot],
        unit="s", utc=True)
    rows = []
    for c in closes:
        c = float(c)
        rows.append([c - 0.05, c + 0.2, c - 0.1, c, 100.0])
    # Forming candle with a wild move: must only contribute current_price.
    rows.append([float(closes[-1]), 200.0, 50.0, 150.0, 100.0])
    raw = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"],
                       index=idx)
    monkeypatch.setattr(pt, "_candles",
                        lambda ex, symbol, timeframe, limit: raw)

    t.scan_5m(sym)
    scan = t.scan[sym]
    assert scan["bar_open_time"] == last_closed_open
    assert scan["close"] == pytest.approx(float(closes[-1]))
    assert scan["current_price"] == pytest.approx(150.0)
    assert scan["open"] == pytest.approx(float(closes[-1]) - 0.05)
    assert scan["high"] == pytest.approx(float(closes[-1]) + 0.2)
    assert scan["low"] == pytest.approx(float(closes[-1]) - 0.1)
    assert scan["rsi"] == pytest.approx(
        float(pt.rsi(pd.Series(closes), settings.RSI_PERIOD).iloc[-1]))
    assert scan["ema20"] == pytest.approx(
        float(pt.ema(pd.Series(closes), settings.EXEC_EMA).iloc[-1]))
    assert t._scan_stale[sym] is False
    assert t._last_market_data_at[sym] is not None


def test_open_rejects_missing_or_invalid_daily_atr(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.scan = {sym: _scan_obj(current_price=100.0)}
    t._sl_mult = {sym: 1.5}
    for bad in (None, 0.0, -1.0, float("nan"), float("inf")):
        t.daily_atr = {} if bad is None else {sym: bad}
        t._open(sym, 1)
        assert sym not in t.positions
    assert any("Daily ATR missing/invalid" in line for line in t.alerts)
    # Invalid SL multiplier is rejected too.
    t.daily_atr = {sym: 2.0}
    t._sl_mult = {sym: 0.0}
    t._open(sym, 1)
    assert sym not in t.positions
    assert any("invalid SL multiplier" in line for line in t.alerts)


def test_manage_position_partial_trailing_runner_and_next_tick_stop(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.regimes = {sym: pt.BULL}
    t._daily_stale = {sym: False}
    t.daily_atr = {sym: 2.0}
    t._sl_mult = {sym: 1.5}
    _make_fresh(t, sym, current_price=100.0)
    t._open(sym, 1)
    pos = t.positions[sym]
    assert pos["status"] == "open"
    entry = pos["entry"]
    qty = pos["qty"]
    atr = 2.0
    target = entry + 1.5 * atr
    assert pos["sl"] == pytest.approx(entry - 1.5 * atr)
    assert pos["target"] == pytest.approx(target)
    assert pos["extreme"] == pytest.approx(entry)

    # First target touched: bank 50%, SL to breakeven (trail not yet active).
    _make_fresh(t, sym, current_price=target + 0.5)
    t._manage_position(sym)
    pos = t.positions[sym]
    assert pos["partial_taken"] is True
    assert pos["status"] == "partial"
    assert pos["remaining_qty"] == pytest.approx(qty / 2.0)
    assert pos["sl"] == pytest.approx(entry)
    exit_fill = (target + 0.5) * (1 - settings.PAPER_SLIPPAGE_RATE)
    part_qty = qty / 2.0
    partial_pnl = ((exit_fill - entry) * part_qty
                   - entry * part_qty * settings.FEE_RATE
                   - exit_fill * part_qty * settings.FEE_RATE)
    assert t._realized == pytest.approx(partial_pnl)

    # 2x ATR favorable excursion activates the 2x ATR trailing stop.
    high = entry + 5.0
    _make_fresh(t, sym, current_price=high)
    t._manage_position(sym)
    pos = t.positions[sym]
    assert pos["extreme"] == pytest.approx(high)
    assert pos["sl"] == pytest.approx(entry + 1.0)

    # Next fresh tick under the trail stops the runner out at that stop.
    stop_tick = entry + 0.5
    _make_fresh(t, sym, current_price=stop_tick)
    t._manage_position(sym)
    assert sym not in t.positions
    stop_fill = stop_tick * (1 - settings.PAPER_SLIPPAGE_RATE)
    final_pnl = ((stop_fill - entry) * part_qty
                 - entry * part_qty * settings.FEE_RATE
                 - stop_fill * part_qty * settings.FEE_RATE)
    assert t._realized == pytest.approx(partial_pnl + final_pnl)


def test_tick_uses_unified_position_manager(sim_trader, monkeypatch):
    t = sim_trader
    sym = "SOL/USDT"
    t.regimes = {sym: pt.BULL}
    t._daily_stale = {sym: False}
    t.daily_atr = {sym: 2.0}
    t._sl_mult = {sym: 1.5}
    _make_fresh(t, sym, current_price=100.0)
    t._open(sym, 1)
    target = t.positions[sym]["target"]
    t._last_daily_refresh = time.time()
    monkeypatch.setattr(t, "_refresh_research_context", lambda: None)

    def fake_scan(s):
        _make_fresh(t, s, current_price=target + 0.5)

    monkeypatch.setattr(t, "scan_5m", fake_scan)
    t.tick()
    assert sym in t.positions
    assert t.positions[sym]["status"] == "partial"


def test_flip_cooldown_blocks_reentry(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.regimes = {sym: pt.BULL}
    t._daily_stale = {sym: False}
    t.daily_atr = {sym: 2.0}
    t._sl_mult = {sym: 1.5}
    _make_fresh(t, sym, current_price=100.0)
    t._open(sym, 1)
    assert sym in t.positions

    # Daily regime flips against the long: close and set the 1h cooldown.
    t.regimes[sym] = pt.BEAR
    _make_fresh(t, sym, current_price=101.0)
    t._manage_position(sym)
    assert sym not in t.positions
    assert sym in t._flip_cooldown

    t._open(sym, 1)
    assert sym not in t.positions
    assert any("regime-flip cooldown active" in line for line in t.alerts)

    t._flip_cooldown[sym] = time.time() - settings.REGIME_FLIP_COOLDOWN - 1.0
    _make_fresh(t, sym, current_price=100.0)
    t._open(sym, 1)
    assert sym in t.positions


def test_open_enforces_max_concurrent_positions(sim_trader, monkeypatch):
    t = sim_trader
    sym = "SOL/USDT"
    monkeypatch.setattr(settings, "MAX_CONCURRENT_POSITIONS", 1)
    t.positions = {"XRP/USDT": {"side": 1}}
    t.scan = {sym: _scan_obj(current_price=100.0)}
    t.daily_atr = {sym: 2.0}
    t._sl_mult = {sym: 1.5}
    t._open(sym, 1)
    assert sym not in t.positions
    assert any("max concurrent positions" in line for line in t.alerts)


def _ret_series(values):
    idx = pd.date_range("2026-01-01", periods=len(values), freq="5min",
                        tz="UTC")
    return pd.Series(values, index=idx, dtype=float)


def test_open_correlation_veto_is_side_aware_and_fails_closed(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    base = _ret_series([0.01, -0.01] * 10)
    t.positions = {"XRP/USDT": {"side": 1}}
    t.scan = {sym: _scan_obj(current_price=100.0)}
    t.daily_atr = {sym: 2.0}
    t._sl_mult = {sym: 1.5}
    t._fetch_log_returns = lambda s, window=None: base.copy()
    # Same-direction correlated exposure -> veto.
    t._open(sym, 1)
    assert sym not in t.positions
    assert any("correlation veto" in line for line in t.alerts)

    # Opposite-side correlated exposure is a partial hedge -> allowed.
    t._open(sym, -1)
    assert sym in t.positions

    # Fetch failure fails CLOSED: entry blocked, not silently allowed.
    t.positions = {"XRP/USDT": {"side": 1}}
    t.positions.pop(sym, None)
    t.scan = {sym: _scan_obj(current_price=100.0)}
    t.daily_atr = {sym: 2.0}
    t._sl_mult = {sym: 1.5}

    def boom(s, window=None):
        raise RuntimeError("network down")

    t._fetch_log_returns = boom
    t._open(sym, 1)
    assert sym not in t.positions
    assert any("correlation veto check failed" in line for line in t.alerts)


def test_live_sl_sync_logs_cancel_failure_and_retries(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.live = True
    t.order_symbol = {sym: "SOL/USDT:USDT"}

    class FakeExchange:
        def __init__(self):
            self.cancel_fail = True
            self.calls = []

        def cancel_order(self, order_id, symbol):
            self.calls.append(("cancel", order_id, symbol))
            if self.cancel_fail:
                raise RuntimeError("cancel rejected")

        def create_order(self, symbol, typ, side, qty, price=None, params=None):
            self.calls.append((typ, side, qty, params))
            return {"id": "new-sl"}

    ex = FakeExchange()
    t.ex = ex
    pos = {"side": 1, "remaining_qty": 0.25, "sl": 101.0,
           "sl_order_id": "old-sl", "sl_order_price": 100.0}
    assert t._sync_sl_order(sym, pos, force=True) is False
    assert pos["sl_order_id"] == "old-sl"
    assert pos["sl_order_price"] == 100.0
    assert any("SL cancel failed" in line for line in t.alerts)
    assert not any(c[0] == "STOP_MARKET" for c in ex.calls)

    ex.cancel_fail = False
    assert t._sync_sl_order(sym, pos, force=True) is True
    assert pos["sl_order_id"] == "new-sl"
    assert pos["sl_order_price"] == pytest.approx(101.0)
    stop_calls = [c for c in ex.calls if c[0] == "STOP_MARKET"]
    assert stop_calls and stop_calls[-1][1] == "sell"
    assert stop_calls[-1][2] == pytest.approx(0.25)
    assert stop_calls[-1][3] == {"stopPrice": 101.0, "reduceOnly": True}


def test_scan_5m_rejects_stale_closed_bars(sim_trader, monkeypatch):
    t = sim_trader
    sym = "SOL/USDT"
    now = time.time()
    # Last closed bar closed over an hour ago -> exceeds max bar age.
    last_closed_open = int((now - 3600) // 300) * 300
    n = 30
    idx = pd.to_datetime(
        [last_closed_open - 300 * (n - 1 - i) for i in range(n)] + [last_closed_open + 300],
        unit="s", utc=True)
    rows = [[100.0, 101.0, 99.0, 100.0, 100.0]] * n
    rows.append([100.0, 101.0, 99.0, 100.0, 100.0])
    raw = pd.DataFrame(rows, columns=["open", "high", "low", "close", "volume"],
                       index=idx)
    monkeypatch.setattr(pt, "_candles",
                        lambda ex, symbol, timeframe, limit: raw)
    with pytest.raises(RuntimeError, match="stale closed 5m bar"):
        t.scan_5m(sym)
    assert t._scan_stale[sym] is True
