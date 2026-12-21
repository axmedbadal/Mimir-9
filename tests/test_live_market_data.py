"""Live market-data freshness, closed-bar signals, and baseline-runner tests."""

import time

import numpy as np
import pandas as pd
import pytest

import scripts.run_phase11 as r11
import web.core.engine as eng
from web.core.engine import MarketEngine, closed_bars_only


def _klines_df(ts_sec, opens, highs, lows, closes, volumes=None):
    if volumes is None:
        volumes = [100.0] * len(closes)
    return pd.DataFrame({
        "ts": [float(t) * 1000.0 for t in ts_sec],
        "open": opens, "high": highs, "low": lows,
        "close": closes, "volume": volumes,
    })


def _closed_5m_frame(now=None, n=60, last_close=150.0):
    now = time.time() if now is None else float(now)
    slot = int(now // 300) * 300
    last_closed_open = slot - 300
    deltas = np.tile([-0.3, -0.3, -0.3, -0.3, 0.1], (n + 4) // 5)[:n]
    closes = 100.0 + np.cumsum(deltas)
    ts = [last_closed_open - 300 * (n - 1 - i) for i in range(n)] + [slot]
    opens = [float(closes[i]) - 0.05 for i in range(n)] + [float(closes[-1])]
    highs = [float(closes[i]) + 0.2 for i in range(n)] + [200.0]
    lows = [float(closes[i]) - 0.1 for i in range(n)] + [50.0]
    close_vals = [float(c) for c in closes] + [float(last_close)]
    return (_klines_df(ts, opens, highs, lows, close_vals),
            last_closed_open, [float(c) for c in closes])


def _daily_frame(now=None, n=50):
    now = time.time() if now is None else float(now)
    day0 = int(now // 86400) * 86400
    ts = [day0 - 86400 * (n - i) for i in range(n)] + [day0]
    closes = [100.0 + 0.5 * i for i in range(n)] + [1.0]  # forming would be BEAR
    opens = [c - 0.4 for c in closes]
    highs = [c + 1.0 for c in closes]
    lows = [c - 1.0 for c in closes]
    return _klines_df(ts, opens, highs, lows, closes)


def test_closed_bars_only_excludes_forming_bar():
    now = 1_700_000_400  # aligned to a 5m boundary
    ts = [now - 900, now - 600, now - 300, now]
    df = pd.DataFrame({"ts": [t * 1000.0 for t in ts],
                       "close": [1.0, 2.0, 3.0, 4.0]})
    out = closed_bars_only(df, "5m", now_ms=now * 1000)
    assert list(out["close"]) == [1.0, 2.0, 3.0]
    assert eng.interval_ms("5m") == 300_000
    with pytest.raises(ValueError):
        eng.interval_ms("7m")


def test_engine_closed_bar_signal_and_freshness_failure(monkeypatch):
    e = MarketEngine(symbols=["SOL"])
    daily = _daily_frame()
    m5, last_closed_open, closed_closes = _closed_5m_frame()

    def ok_fetch(symbol, interval, limit):
        return daily.copy() if interval == "1d" else m5.copy()

    monkeypatch.setattr(eng, "fetch_klines", ok_fetch)
    e.refresh()
    st = e.state["SOL"]
    assert st["regime"] == "BULL"
    assert st["stale"] is False and st["daily_stale"] is False
    assert st["signal"] == 1
    assert st["current_price"] == pytest.approx(150.0)
    assert st["close"] == pytest.approx(150.0)
    assert st["bar_close"] == pytest.approx(closed_closes[-1])
    assert st["bar_open_time"] == last_closed_open
    assert st["bar_close_time"] == last_closed_open + 300
    assert st["open"] == pytest.approx(closed_closes[-1] - 0.05)
    assert st["high"] == pytest.approx(closed_closes[-1] + 0.2)
    assert st["low"] == pytest.approx(closed_closes[-1] - 0.1)
    assert st["rsi_5m"] == pytest.approx(float(
        eng.rsi(pd.Series(closed_closes), eng.RSI_PERIOD).iloc[-1]))
    assert st["ema20_5m"] == pytest.approx(float(
        eng.ema(pd.Series(closed_closes), eng.EXEC_EMA).iloc[-1]))
    assert isinstance(st["last_market_data_at"], float)
    assert st["updated"] == st["last_market_data_at"]
    assert e.is_market_data_stale("SOL") is False
    assert e.is_market_data_stale("SOL", now=st["last_market_data_at"] + 30) is False
    assert e.is_market_data_stale("SOL", now=st["last_market_data_at"] + 61) is True

    updated_before = st["updated"]
    last_before = st["last_market_data_at"]

    def fail_fetch(symbol, interval, limit):
        raise RuntimeError("network down")

    monkeypatch.setattr(eng, "fetch_klines", fail_fetch)
    # Skip the daily attempt so this asserts the 5m failure path specifically.
    e._last_daily_fetch["SOL"] = time.time()
    e.refresh()
    st_fail = e.state["SOL"]
    assert st_fail is st  # mutated in place, no new timestamped snapshot
    assert st_fail["updated"] == updated_before
    assert st_fail["last_market_data_at"] == last_before
    assert st_fail["stale"] is True
    assert st_fail["signal"] == 0
    assert "5m refresh failed" in st_fail["stale_reason"]
    assert e.is_market_data_stale("SOL") is True
    assert e.is_market_data_stale("SOL",
                                  now=last_before + 1) is True


def test_engine_stale_closed_bar_raises_and_marks_stale(monkeypatch):
    e = MarketEngine(symbols=["SOL"])
    old_m5, _, _ = _closed_5m_frame(now=time.time() - 3600)

    def fetch(symbol, interval, limit):
        if interval == "1d":
            return _daily_frame()
        return old_m5.copy()

    monkeypatch.setattr(eng, "fetch_klines", fetch)
    e.refresh()
    st = e.state["SOL"]
    assert st["stale"] is True
    assert st["updated"] is None and st["last_market_data_at"] is None
    assert st["signal"] == 0
    assert e.is_market_data_stale("SOL") is True


def test_daily_refresh_failure_keeps_prior_regime_but_blocks_entries(monkeypatch):
    e = MarketEngine(symbols=["SOL"])
    daily = _daily_frame()
    m5, _, _ = _closed_5m_frame()

    def ok_fetch(symbol, interval, limit):
        return daily.copy() if interval == "1d" else m5.copy()

    monkeypatch.setattr(eng, "fetch_klines", ok_fetch)
    e.refresh()
    assert e.state["SOL"]["signal"] == 1
    before_updated = e.state["SOL"]["updated"]

    calls = []

    def fail_daily(symbol, interval, limit):
        calls.append(interval)
        if interval == "1d":
            raise RuntimeError("daily endpoint down")
        return m5.copy()

    monkeypatch.setattr(eng, "fetch_klines", fail_daily)
    # Force daily re-fetch; 5m succeeds so freshness timestamp advances, but
    # daily_stale blocks signals/entries until the daily refresh recovers.
    e._last_daily_fetch["SOL"] = 0.0
    e.refresh()
    st = e.state["SOL"]
    assert "1d" in calls
    assert st["daily_stale"] is True
    assert st["signal"] == 0
    assert st["updated"] >= before_updated
    assert e.is_market_data_stale("SOL") is True


def test_phase11_runner_explicitly_disables_research_filters(monkeypatch):
    assert r11.BASELINE_FILTER == {"enabled": False}
    captured = []

    class FakeResult:
        trades = []
        halted = False
        halt_cause = None

        def metrics(self):
            return {"trades": 0}

    class FakeBacktest:
        def __init__(self, **kwargs):
            captured.append(kwargs)

        def run(self, progress=None):
            return FakeResult()

    monkeypatch.setattr(r11, "WalkForwardBacktest", FakeBacktest)
    monkeypatch.setattr(r11, "_report", lambda *a, **k: None)
    r11._run(0.0, "GROSS raw", smoke=True)
    assert len(captured) == 1
    assert captured[0]["research_filter"] == {"enabled": False}
    assert captured[0]["train_candles"] == 2000
    assert captured[0]["test_candles"] == 500
    assert captured[0]["step_candles"] == 100000
