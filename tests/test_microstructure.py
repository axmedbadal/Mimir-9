"""Causality tests for daily-macro alignment in the feature matrix."""

import numpy as np
import pandas as pd

from features.microstructure import _resample_macro, compute_feature_matrix


def _make_primary(index):
    n = len(index)
    close = np.full(n, 100.0)
    return pd.DataFrame({
        "open": close,
        "high": close + 0.5,
        "low": close - 0.5,
        "close": close,
        "volume": np.full(n, 1000.0),
    }, index=index)


def test_resample_macro_labels_bucket_at_close_time():
    idx = pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")
    macro = pd.DataFrame({
        "open": [100.0, 110.0, 120.0],
        "high": [101.0, 111.0, 121.0],
        "low": [99.0, 109.0, 119.0],
        "close": [100.0, 110.0, 120.0],
        "volume": [1.0, 1.0, 1.0],
    }, index=idx)
    out = _resample_macro(macro)
    # first bucket's value becomes known at the NEXT day's open, not its own
    assert out.index[0] == idx[0] + pd.Timedelta(days=1)
    assert out["close"].iloc[0] == 100.0
    assert out["close"].iloc[1] == 110.0


def test_feature_matrix_macro_features_are_causal():
    # 3 days of 5m bars (UTC), one per day close level visible in macro data
    idx = pd.date_range("2024-01-01 00:00", "2024-01-03 23:55", freq="5min", tz="UTC")
    primary = _make_primary(idx)

    d_idx = pd.date_range("2024-01-01", periods=2, freq="D", tz="UTC")
    macro = pd.DataFrame({
        "open": [100.0, 200.0],
        "high": [100.0, 200.0],
        "low": [100.0, 200.0],
        "close": [100.0, 200.0],
        "volume": [1.0, 1.0],
    }, index=d_idx)

    fmat = compute_feature_matrix(primary, macro)

    # Day 1: no completed daily bucket is known yet -> NaN
    day1 = fmat.loc["2024-01-01"]
    assert day1["f_macro_close"].isna().all()

    # Day 2: only day 1's completed close (100) may be visible, NOT day 2's close (200)
    day2 = fmat.loc["2024-01-02"]
    assert (day2["f_macro_close"] == 100.0).all()

    # Day 3 (third day) sees day 2's completed close (200)
    fmat_full = compute_feature_matrix(primary, pd.DataFrame({
        "open": [100.0, 200.0, 300.0],
        "high": [100.0, 200.0, 300.0],
        "low": [100.0, 200.0, 300.0],
        "close": [100.0, 200.0, 300.0],
        "volume": [1.0, 1.0, 1.0],
    }, index=pd.date_range("2024-01-01", periods=3, freq="D", tz="UTC")))
    day3 = fmat_full.loc["2024-01-03"]
    assert (day3["f_macro_close"] == 200.0).all()
    assert (day3["f_macro_close"] == 300.0).sum() == 0
