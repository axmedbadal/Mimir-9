"""Standalone Phase 12 paper trader tests (SIM mode, no network)."""

import pytest

from config import settings
import paper_trader as pt


@pytest.fixture
def sim_trader(monkeypatch):
    monkeypatch.setattr(settings, "BINANCE_TESTNET_API_KEY", "")
    monkeypatch.setattr(settings, "BINANCE_TESTNET_SECRET", "")
    return pt.PaperTrader(symbols=["SOL/USDT"], position_usd=10.0)


def test_trigger_accepts_wick_touch_and_uses_shared_rules(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.regimes = {sym: pt.BULL}
    t._daily_stale = {sym: False}
    t._rsi_long = {sym: 35}
    t._rsi_short = {sym: 65}
    # close above EMA20 but wick pierced EMA20 -> phase 11 touch semantics LONG
    t.scan = {sym: {"open": 100.0, "high": 101.0, "low": 99.5, "close": 100.5,
                    "rsi": 30.0, "ema20": 100.0}}
    side, msg = t._trigger(sym)
    assert side == 1 and "LONG" in msg
    # no touch -> no signal
    t.scan[sym]["low"] = 100.2
    assert t._trigger(sym)[0] == 0

    # BEAR short with wick touch above EMA20
    t.regimes[sym] = pt.BEAR
    t.scan[sym].update({"open": 100.0, "high": 100.5, "low": 99.0, "close": 99.8,
                        "rsi": 70.0, "ema20": 100.0})
    side, msg = t._trigger(sym)
    assert side == -1 and "SHORT" in msg


def test_open_uses_high_vol_sl_mult_and_sim_slippage(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.scan = {sym: {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                    "rsi": 30.0, "ema20": 100.0}}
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
    t.scan[sym] = {"open": 110.0, "high": 110.0, "low": 109.0, "close": 110.0}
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
    t.scan[sym] = {"open": 110.0, "high": 110.0, "low": 109.0, "close": 110.0}
    t._close(sym, "test")
    assert sym in t.positions
    assert t._realized == 0.0


def test_live_open_sl_failure_emergency_closes(sim_trader):
    t = sim_trader
    sym = "SOL/USDT"
    t.live = True
    t.order_symbol = {sym: "SOL/USDT:USDT"}
    t.scan = {sym: {"open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
                    "rsi": 30.0, "ema20": 100.0}}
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
