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
