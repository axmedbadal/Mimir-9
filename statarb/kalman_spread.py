"""MIMIR-9: Institutional stat-arb via Kalman Filter for dynamic hedge ratios.

Static OLS hedge ratios break down in crypto. A Kalman Filter estimates a
time-VARYING sensitivity (beta_t) between a lead/quote pair, updated online as new
5m bars arrive (strictly causal - beta_t uses only data up to t).

Spread   = log(lead) - beta_t * log(quote)
Z-Score  = standardised spread over rolling window.
Half-Life= Ornstein-Uhlenbeck mean-reversion estimate.
Trade    : |Z| > 2.2 AND half-life < 30 periods.
"""

import numpy as np
import pandas as pd

from config import settings
from features.indicators import half_life_ou


# ---- Kalman filter state-space model for time-varying beta ----
class KalmanBeta:
    """Online Kalman estimation of y = a + b*x with time-varying b (random walk).
    Returns arrays of (a_t, b_t) over the whole series (causal - uses only data <= t)."""

    def __init__(self, delta=1e-5, r=1e-3, q=1e-4, n=8):
        self.delta = delta
        self.r = r
        self.q = q
        self.n = n          # number of points for initial OLS seed
        self._init = False

    def fit_predict(self, y, x):
        """y, x: 1-D numpy arrays. Returns (alpha[], beta[]) arrays length len(y)."""
        y = np.asarray(y, dtype=float)
        x = np.asarray(x, dtype=float)
        T = len(y)
        alphas = np.zeros(T)
        betas = np.zeros(T)
        # seed with OLS on first n points
        if T < self.n:
            raise ValueError("need at least n points")
        A = np.c_[np.ones(self.n), x[:self.n]]
        theta = np.linalg.lstsq(A, y[:self.n], rcond=None)[0]
        alphas[:self.n] = theta[0]
        betas[:self.n] = theta[1]
        P = np.eye(2) * 10.0
        alpha, beta = theta
        for k in range(self.n, T):
            # state transition: alpha ~, beta ~ random walk (state stays, P grows by Q)
            P = P + np.array([[self.q, 0.0], [0.0, self.q]])
            # observation: y = [1, x_k] . theta
            H = np.array([[1.0, x[k]]])
            innov = y[k] - (alpha + beta * x[k])
            S = H @ P @ H.T + self.r
            K = (P @ H.T) / S      # 2x1 Kalman gain
            theta_new = np.array([alpha, beta]) + K.flatten() * innov
            P = (np.eye(2) - np.outer(K, H)) @ P
            alpha, beta = theta_new
            alphas[k] = alpha
            betas[k] = beta
        return alphas, betas


def kalman_spread(lead_df, quote_df, delta=1e-5, r=1e-3, q=1e-4,
                  z_window=50, half_life_window=60):
    """Compute Kalman spread + z-score + half-life for (lead, quote) aligned by index.
    Returns a DataFrame indexed by ts with columns: beta, spread, zscore, half_life."""
    # align on union of timestamps using causal ffill
    lead = np.log(lead_df["close"])
    quote = np.log(quote_df["close"])
    df = pd.DataFrame({"lead": lead, "quote": quote}).sort_index()
    df["lead"] = df["lead"].ffill()
    df["quote"] = df["quote"].ffill()
    df = df.dropna()

    kf = KalmanBeta(delta=delta, r=r, q=q)
    alphas, betas = kf.fit_predict(df["lead"].values, df["quote"].values)
    df["alpha"] = alphas
    df["beta"] = betas
    df["spread"] = df["lead"] - df["beta"] * df["quote"]
    # standardised spread (tradeable, mean-zero per window)
    mu = df["spread"].rolling(z_window).mean()
    sd = df["spread"].rolling(z_window).std(ddof=0)
    df["zscore"] = (df["spread"] - mu) / sd.replace(0.0, np.nan)
    # half-life: causal O-U on rolling window (overwrite each step is expensive ->
    # compute on a rolling sub-series using the causal-looking window)
    hl = df["spread"].rolling(half_life_window) \
        .apply(lambda s: half_life_ou(s), raw=True)
    df["half_life"] = hl
    return df


def generate_signals(spread_df, z_entry=2.2, hl_max=30):
    """Stat-arb signal frame. +1 long spread (lead underpriced), -1 short spread."""
    sig = pd.Series(0, index=spread_df.index, dtype=int)
    reason = pd.Series("", index=spread_df.index, dtype=object)
    z = spread_df["zscore"]
    hl = spread_df["half_life"]
    long_ok = (z <= -z_entry) & (hl < hl_max)
    short_ok = (z >= z_entry) & (hl < hl_max)
    sig[long_ok] = 1
    sig[short_ok] = -1
    reason[long_ok] = "kalman_z_low"
    reason[short_ok] = "kalman_z_high"
    out = pd.DataFrame(index=spread_df.index)
    out["signal"] = sig
    out["zscore"] = z
    out["half_life"] = hl
    out["beta"] = spread_df["beta"]
    out["reason"] = reason
    return out


if __name__ == "__main__":
    from data.fetcher import load_multi_timeframe
    a = load_multi_timeframe("ETH/USDT")["df"]
    b = load_multi_timeframe("SOL/USDT")["df"]
    sp = kalman_spread(a, b)
    sg = generate_signals(sp)
    print("Stat-arb signal distribution:\n", sg["signal"].value_counts().to_dict())
    print(sp[["beta", "zscore", "half_life"]].dropna().tail(5).round(4))
    print("Latest half-life:", sp["half_life"].dropna().iloc[-1].round(2),
          "| latest z:", round(sp["zscore"].iloc[-1], 3))