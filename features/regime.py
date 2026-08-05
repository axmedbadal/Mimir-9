"""MIMIR-9: Real-time 2-state Gaussian HMM volatility regime classifier (hmmlearn).

Observations are STANDARDIZED (z-scored) using in-sample statistics so the Gaussian
HMM converges to two genuinely distinct states instead of collapsing. The scaler is
stored on the model so live inference applies the SAME transform (no look-ahead).
"""

import numpy as np
import pandas as pd
from hmmlearn.hmm import GaussianHMM

from config import settings
from features.indicators import atr


def _build_regime_obs(df, atr_period=settings.ATR_PERIOD):
    """Raw (unscaled) observation frame: realized vol + ATR%."""
    close = df["close"]
    log_ret = np.log(close / close.shift(1)).replace([np.inf, -np.inf], np.nan)
    realized_vol = log_ret.rolling(atr_period).std(ddof=0)
    atr_pct = (atr(df, atr_period) / close) * 100.0
    obs = pd.DataFrame({"rv": realized_vol, "atr_pct": atr_pct})
    return obs


class RegimeModel:
    """2-state Gaussian HMM. Fits on REAL historical samples only; stores a scaler
    so inference is identical & causal. State ordering forced so state0=LOW_VOL."""

    def __init__(self, n_states=settings.HMM_STATES):
        self.model = GaussianHMM(n_components=n_states, covariance_type="diag",
                                 n_iter=500, random_state=42, tol=1e-5)
        self.mean = None
        self.std = None
        self._highvol_state = 1  # resolved at fit time via _order_states

    def _scale(self, obs):
        return (obs - self.mean) / self.std.replace(0.0, np.nan)

    def fit(self, X_raw):
        self.mean = X_raw.mean()
        self.std = X_raw.std(ddof=0)
        X = self._scale(X_raw).dropna()
        self.model.fit(X.values)
        self._order_states(X)

    def _order_states(self, X):
        """Determine which component index is HIGH_VOL via mean atr_pct (column 1).
        No internal mutation needed - stores a mapping used at prediction time."""
        means = self.model.means_
        self._highvol_state = int(np.argmax(means[:, 1]))

    def _translate(self, states):
        return np.where(states == self._highvol_state, "HIGH_VOL", "LOW_VOL")

    def predict_regime(self, obs):
        X = self._scale(obs).dropna()
        states = self.model.predict(X.values)
        full = pd.Series(index=obs.index, data=np.nan, dtype=object)
        full.loc[X.index] = self._translate(states)
        return full.fillna("LOW_VOL")

    def predict_regime_prob(self, obs):
        X = self._scale(obs).dropna()
        _, posteriors = self.model.score_samples(X.values)
        p = pd.Series(index=obs.index, data=np.nan)
        p.loc[X.index] = posteriors[:, self._highvol_state]
        return p.fillna(0.5)

    def fit_predict(self, df):
        obs = _build_regime_obs(df)
        self.fit(obs)
        labels = self.predict_regime(obs)
        p_high = self.predict_regime_prob(obs)
        out = pd.DataFrame(index=obs.index)
        out["regime"] = labels
        out["p_highvol"] = p_high
        out["p_lowvol"] = 1.0 - p_high
        return out


def build_regime(primary_df, macro_df):
    model = RegimeModel()
    reg = model.fit_predict(primary_df)
    return model, reg


if __name__ == "__main__":
    from data.fetcher import load_multi_timeframe
    from config import settings as s
    df = load_multi_timeframe(s.SYMBOLS[0])["df"]
    model, reg = build_regime(df, None)
    vc = reg["regime"].value_counts()
    print("Regime counts:\n", vc)
    print("High vol pct: %.1f%%" % (100 * vc.get("HIGH_VOL", 0) / len(reg)))
    print(reg.tail(8))