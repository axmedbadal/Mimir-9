"""Backtest lookahead, classification, and ML split/dtype tests."""

import numpy as np
import pandas as pd
import pytest

from backtest.engine import WalkForwardBacktest
from ml.transformer_model import (
    FeatureScaler, OracleTransformer, split_70_15_15, predict_prob,
)


def test_trailing_stop_does_not_use_same_bar_high():
    idx = pd.date_range("2024-01-01", periods=5, freq="5min", tz="UTC")
    df = pd.DataFrame({
        "open":   [100.0, 101.0, 103.0, 103.0, 103.0],
        "high":   [101.0, 105.0, 104.0, 103.0, 103.0],
        "low":    [99.0,  103.0, 102.0, 103.0, 103.0],
        "close":  [100.0, 104.0, 103.0, 103.0, 103.0],
        "volume": [1e12] * 5,
        "f_macro_atr14": [1.0] * 5,
        "f_sl_atr_mult": [1.0] * 5,
        "f_daily_regime": [1.0] * 5,
    }, index=idx)
    sig = pd.DataFrame({"signal": [1, 0, 0, 0, 0]}, index=idx)
    exit_cfg = {
        "sl_atr": 2.0,
        "sl_atr_col": "f_sl_atr_mult",
        "be_atr": 1.0,
        "trail_atr": 1.0,
        "time_stop": None,
        "atr_col": "f_macro_atr14",
    }
    bt = WalkForwardBacktest(symbols=["SOL/USDT"], exit_cfg=exit_cfg, data_cache=False)
    trades = []
    bt._simulate_symbol(df, sig, 1000.0, "SOL/USDT", {}, trades)
    assert len(trades) == 1
    tr = trades[0]
    # Bar 1 makes the new high (105) AND has a low of 103. Under the old
    # same-bar bug the trail (105-1=104) would stop the trade on bar 1.
    # Fixed: bar 1 only updates HH; the stop is tested from bar 2 onwards.
    assert tr.hold_candles == 2
    assert tr.exit_time == idx[2]
    assert tr.exit_reason == "trailing_stop"
    # gap-through open (103 < computed stop 104) fills at the bar open
    assert tr.exit_price == pytest.approx(103.0 * (1 - 0.0005), rel=1e-3)
    assert tr.entry_regime == "BULL"


def test_unified_scale_out_runner_and_trailing_accounting():
    from backtest.engine import slippage_model

    idx = pd.date_range("2026-01-01", periods=6, freq="5min", tz="UTC")
    atr = 2.0
    frame = pd.DataFrame({
        "open":   [100.0, 101.0, 105.0, 104.0, 104.0, 104.0],
        "high":   [101.0, 106.0, 107.0, 104.0, 104.0, 104.0],
        "low":    [99.0,  100.9, 101.0, 103.0, 103.0, 103.0],
        "close":  [100.0, 105.0, 104.0, 104.0, 104.0, 104.0],
        "volume": [1e12] * 6,
        "f_macro_atr14": [atr] * 6,
    }, index=idx)
    sig = pd.DataFrame({"signal": [1, 0, 0, 0, 0, 0]}, index=idx)
    exit_cfg = {
        "sl_atr": 1.5, "be_atr": 2.0, "trail_atr": 2.0,
        "time_stop": None, "atr_col": "f_macro_atr14",
    }
    bt = WalkForwardBacktest(
        symbols=["SOL/USDT"], exit_cfg=exit_cfg, data_cache=False,
        research_filter={"enabled": False})
    trades = []
    bt._simulate_symbol(frame, sig, 1000.0, "SOL/USDT", {}, trades)
    assert len(trades) == 1
    tr = trades[0]
    assert tr.exit_reason == "trailing_stop"
    assert tr.hold_candles == 2
    assert tr.partial_taken is True
    assert tr.partial_price is not None

    # Recompute every leg with the same fee/slippage model as the engine.
    notional = 500.0
    vol_1m = 1e12 / 5.0
    entry_slip = slippage_model(notional / 100.0, vol_1m)
    entry = 100.0 * (1.0 + entry_slip)
    units = notional / entry
    part_qty = units * 0.5
    target = entry + 1.5 * atr
    part_slip = slippage_model(part_qty, vol_1m)
    part_fill = target * (1.0 - part_slip)
    part_fee = part_qty * part_fill * bt.fee_rate
    partial_pnl = (part_fill - entry) * part_qty - part_fee

    stop = (106.0 - 2.0 * atr)  # bar1 high 106 sets extreme; trail 2xATR
    stop = max(entry, stop, entry - 1.5 * atr)
    rem = units - part_qty
    exit_slip = slippage_model(rem, vol_1m)
    exit_px = stop * (1.0 - exit_slip)
    exit_fee = rem * exit_px * bt.fee_rate
    final_leg = (exit_px - entry) * rem - exit_fee
    entry_fee = notional * bt.fee_rate
    total = final_leg + partial_pnl - entry_fee

    assert tr.partial_qty == pytest.approx(part_qty)
    assert tr.partial_price == pytest.approx(part_fill)
    assert tr.partial_pnl_usd == pytest.approx(partial_pnl)
    assert tr.exit_price == pytest.approx(exit_px)
    assert tr.pnl_usd == pytest.approx(total)


def test_unified_stop_is_checked_before_target_on_same_bar():
    idx = pd.date_range("2026-01-01", periods=4, freq="5min", tz="UTC")
    frame = pd.DataFrame({
        "open":   [100.0, 100.0, 100.0, 100.0],
        "high":   [101.0, 120.0, 101.0, 101.0],
        "low":    [99.0,  80.0,  99.0,  99.0],
        "close":  [100.0, 100.0, 100.0, 100.0],
        "volume": [1e12] * 4,
        "f_macro_atr14": [2.0] * 4,
    }, index=idx)
    sig = pd.DataFrame({"signal": [1, 0, 0, 0]}, index=idx)
    exit_cfg = {
        "sl_atr": 1.5, "be_atr": 2.0, "trail_atr": 2.0,
        "time_stop": None, "atr_col": "f_macro_atr14",
    }
    bt = WalkForwardBacktest(
        symbols=["SOL/USDT"], exit_cfg=exit_cfg, data_cache=False,
        research_filter={"enabled": False})
    trades = []
    bt._simulate_symbol(frame, sig, 1000.0, "SOL/USDT", {}, trades)
    assert len(trades) == 1
    tr = trades[0]
    # Bar 1 spans both the initial stop and the first target: stop wins and
    # no scale-out happens.
    assert tr.exit_time == idx[1]
    assert tr.exit_reason == "trailing_stop"
    assert tr.partial_taken is False
    assert tr.partial_pnl_usd == 0.0


def _flat_fold_frame(n=6):
    idx = pd.date_range("2026-01-01", periods=n, freq="5min", tz="UTC")
    return idx, pd.DataFrame({
        "open": 100.0, "high": 101.0, "low": 99.0, "close": 100.0,
        "volume": 1e9, "f_macro_atr14": 2.0,
    }, index=idx)


def test_portfolio_constraints_iterate_to_fixed_point(monkeypatch):
    import backtest.engine as eng

    sym = "SOL/USDT"
    idx, frame = _flat_fold_frame(6)

    def fake_compute(df_slice, macro):
        return df_slice.copy()

    def fake_signals(df_features, regime_series=None):
        return pd.DataFrame({"signal": [1] * len(df_features)},
                            index=df_features.index)

    monkeypatch.setattr(eng, "compute_feature_matrix", fake_compute)
    monkeypatch.setattr(eng, "generate_signals", fake_signals)
    bt = eng.WalkForwardBacktest(
        symbols=[sym], data_cache=False, train_candles=2, test_candles=4,
        step_candles=4, exit_cfg={"time_stop": 1},
        research_filter={"enabled": False})
    bt._load = lambda: {sym: {"df": frame, "macro": frame}}
    calls = []

    def fake_constraints(trades_by_sym, logret_df):
        calls.append({s: [t.entry_idx for t in trs]
                      for s, trs in trades_by_sym.items()})
        rejected = {}
        for s, trs in trades_by_sym.items():
            for tr in trs:
                rejected.setdefault(s, set()).add(tr.entry_idx)
        return rejected

    bt._apply_portfolio_constraints = fake_constraints
    res = bt.run()
    # Each pass reveals the next entry (0 -> 1 -> 2 -> no trade): the loop
    # keeps simulating until no new rejection appears.
    assert calls == [
        {sym: [0, 2]},
        {sym: [1]},
        {sym: []},
    ]
    assert res.trades == []


def test_correlation_warmup_uses_train_plus_test_returns(monkeypatch):
    import backtest.engine as eng

    sym = "SOL/USDT"
    idx, frame = _flat_fold_frame(10)

    monkeypatch.setattr(eng, "compute_feature_matrix",
                        lambda df_slice, macro: df_slice.copy())
    monkeypatch.setattr(
        eng, "generate_signals",
        lambda df_features, regime_series=None: pd.DataFrame(
            {"signal": [0] * len(df_features)}, index=df_features.index))
    bt = eng.WalkForwardBacktest(
        symbols=[sym], data_cache=False, train_candles=4, test_candles=4,
        step_candles=4, research_filter={"enabled": False})
    bt._load = lambda: {sym: {"df": frame, "macro": frame}}
    seen = {}

    def capture(trades_by_sym, logret_df):
        seen["index"] = logret_df.index
        return {}

    bt._apply_portfolio_constraints = capture
    bt.run()
    # Fold test window is 4 bars, but the log-return grid must include the
    # preceding train window so the correlation roll-up is warm at test start.
    assert len(seen["index"]) == 8
    assert seen["index"][0] == idx[0]


def test_split_70_15_15_is_chronological_and_purged():
    X = np.arange(100, dtype=np.float32).reshape(50, 2)
    y = np.arange(50, dtype=np.float32)
    (Xtr, ytr), (Xv, yv), (Xte, yte) = split_70_15_15(X, y, purge=3)
    # 70% train, 15% val/test with 3-sample purge gaps, strictly time ordered
    # train = rows [0:35], val = rows [38:42], test = rows [45:50]
    assert len(Xtr) == 35
    assert Xtr[0, 0] == 0 and Xtr[-1, 0] == 68
    assert Xv[0, 0] == 76 and Xv[-1, 0] == 82
    assert Xte[0, 0] == 90 and Xte[-1, 0] == 98
    assert Xtr[-1, 0] < Xv[0, 0] < Xv[-1, 0] < Xte[0, 0]
    # deterministic, no shuffling
    (Xtr2, _), _, _ = split_70_15_15(X, y, purge=3)
    assert np.array_equal(Xtr, Xtr2)
    with pytest.raises(ValueError):
        split_70_15_15(X[:5], y[:5], purge=3)


def test_predict_prob_accepts_float64_windows():
    model = OracleTransformer(
        n_features=2, lookback=2, d_model=8, nhead=2, d_ff=16,
        dropout=0.0, n_layers=1)
    model.eval()
    scaler = FeatureScaler()
    rng = np.random.RandomState(0)
    fit_data = rng.normal(size=(20, 2))
    scaler.fit(fit_data)
    window = rng.normal(size=(2, 2))  # float64 default
    p = predict_prob(model, scaler, ["a", "b"], window)
    assert isinstance(p, float)
    assert np.isfinite(p) and 0.0 <= p <= 1.0
