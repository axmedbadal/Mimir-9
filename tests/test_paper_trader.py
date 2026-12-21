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
