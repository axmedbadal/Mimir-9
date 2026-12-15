"""MIMIR-9: The Oracle - a lightweight Transformer Encoder for time series direction.

Input : 20-candle lookback of the feature matrix (window of CAUSAL features).
Arch  : Linear proj -> N x TransformerEncoder(2 layers, nhead=4, d_ff=128, drop=0.4)
        -> Global Average Pooling -> Dense(1, Sigmoid) -> P(up / profitable next bar).
Loss  : BinaryCrossEntropy. Chronological 70/15/15 split with a purge gap
        (lookback-1 samples) to prevent overlapping windows crossing splits.
        Early stopping (patience=10).
"""

import os
import sys
import numpy as np
import pandas as pd
import torch
import torch.nn as nn

import os.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import settings


class FeatureScaler:
    """Fitted per-column mean/std, applied identically at train & inference (causal)."""
    def __init__(self):
        self.mean = None
        self.std = None

    def fit(self, X):
        self.mean = np.nanmean(X, axis=0)
        self.std = np.nanstd(X, axis=0)
        self.std[self.std == 0] = 1.0

    def transform(self, X):
        import copy
        x = copy.deepcopy(X)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return (x - self.mean) / self.std


class OracleTransformer(nn.Module):
    def __init__(self, n_features, lookback=settings.LOOKBACK, d_model=settings.D_MODEL,
                 nhead=settings.N_HEADS, d_ff=settings.D_FF, dropout=settings.DROPOUT,
                 n_layers=settings.N_TRANSFORMER_LAYERS):
        super().__init__()
        self.proj = nn.Linear(n_features, d_model)
        self.pos_enc = nn.Parameter(torch.zeros(1, lookback, d_model))
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_ff,
            dropout=dropout, batch_first=True, activation="gelu")
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=n_layers)
        self.head = nn.Sequential(
            nn.Linear(d_model, 32), nn.ReLU(), nn.Dropout(dropout), nn.Linear(32, 1)
        )

    def forward(self, x):           # x: (B, lookback, n_features)
        x = self.proj(x) + self.pos_enc
        x = self.encoder(x)
        x = x.mean(dim=1)           # global average pooling
        return torch.sigmoid(self.head(x)).squeeze(-1)


def make_window_dataset(fmat, lookback=settings.LOOKBACK,
                        label_horizon=settings.ORACLE_LABEL_HORIZON):
    """Build (samples, labels) causal windows. Label = sign(close[t+h] > close[t]),
    i.e. whether price is higher `h` bars after the decision bar. A 1-bar sign is near
    noise on 1H; a 6-12 bar horizon gives the transformer real, learnable signal.

    Drops feature columns that are mostly-unobserved (e.g. sparse funding / all-NaN OI)
    so windows can be fully observed; skips any residual warm-up NaN rows. No leakage."""
    cols_all = [c for c in fmat.columns if c.startswith("f_") and c != "f_fwd_ret"]
    # keep columns that are >=95% observed over the sample (drop funding/OI-style gaps)
    feat_cols = [c for c in cols_all if fmat[c].notna().mean() >= 0.95]
    X = fmat[feat_cols].values
    close = fmat["close"].values
    rows = []
    ys = []
    n = len(fmat)
    for i in range(lookback, n - label_horizon):
        win = X[i - lookback + 1:i + 1]     # exactly `lookback` rows, ending at decision bar i
        lab = float(close[i + label_horizon] > close[i])
        if np.isnan(win).any():
            continue
        rows.append(win)
        ys.append(lab)
    if not rows:
        raise RuntimeError("No valid windows after NaN filtering")
    return np.array(rows, dtype=np.float32), np.array(ys, dtype=np.float32), feat_cols


def split_70_15_15(X, y, purge=0):
    """Chronological split: train / val / test in time order.

    ``purge`` samples are dropped at each boundary so that overlapping
    lookback windows (``purge = lookback - 1``) cannot leak across train/val
    or val/test. No shuffling.
    """
    n = len(X)
    purge = max(0, int(purge))
    tr_end = int(n * settings.TRAIN_SPLIT)
    val_end = int(n * (settings.TRAIN_SPLIT + settings.VAL_SPLIT))
    val_start = tr_end + purge
    test_start = val_end + purge
    if tr_end <= 0 or val_start >= val_end or test_start >= n:
        raise ValueError(
            f"not enough samples for chronological split: n={n} purge={purge}")
    return ((X[:tr_end], y[:tr_end]),
            (X[val_start:val_end], y[val_start:val_end]),
            (X[test_start:], y[test_start:]))


def train_oracle(fmat, path=None, epochs=settings.EPOCHS,
                 patience=settings.EARLY_STOP_PATIENCE, verbose=True, purge=None):
    path = path or settings.ORACLE_PATH
    if purge is None:
        purge = max(0, int(settings.LOOKBACK) - 1)
    X, y, feat_cols = make_window_dataset(fmat)
    (Xtr, ytr), (Xv, yv), (Xte, yte) = split_70_15_15(X, y, purge=purge)

    scaler = FeatureScaler()
    # fit scaler on training windows only, reshape to 2D for per-column stats
    scaler.fit(Xtr.reshape(-1, Xtr.shape[2]))

    Xtr_s = scaler.transform(Xtr).reshape(Xtr.shape).astype(np.float32)
    Xv_s = scaler.transform(Xv).reshape(Xv.shape).astype(np.float32)
    Xte_s = scaler.transform(Xte).reshape(Xte.shape).astype(np.float32)

    model = OracleTransformer(X.shape[2], lookback=X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = nn.BCELoss()
    Xtr_t = torch.from_numpy(Xtr_s); ytr_t = torch.from_numpy(ytr)
    Xv_t = torch.from_numpy(Xv_s); yv_t = torch.from_numpy(yv)

    best_val = float("inf")
    best_state = None
    no_improve = 0
    for ep in range(1, epochs + 1):
        model.train()
        perm = torch.randperm(len(Xtr_t))
        bsz = 256
        running = 0.0
        nb = 0
        for s in range(0, len(perm), bsz):
            idx = perm[s:s + bsz]
            xb, yb = Xtr_t[idx], ytr_t[idx]
            opt.zero_grad()
            out = model(xb)
            loss = crit(out, yb)
            loss.backward()
            opt.step()
            running += loss.item()
            nb += 1
        model.eval()
        with torch.no_grad():
            vloss = crit(model(Xv_t), yv_t).item()
            vacc = acc(model, Xv_t, yv_t)
        if vloss < best_val - 1e-4:
            best_val = vloss
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            no_improve = 0
        else:
            no_improve += 1
        if verbose and (ep % 10 == 0 or ep == 1):
            print(f"  epoch {ep:3d} | train_loss {running/nb:.4f} | "
                  f"val_loss {vloss:.4f} | val_acc {vacc*100:.1f}%")
        if no_improve >= patience:
            if verbose:
                print(f"  early stop at epoch {ep}")
            break

    model.load_state_dict(best_state)
    torch.save({
        "state_dict": best_state,
        "n_features": X.shape[2],
        "lookback": X.shape[1],
        "scaler_mean": scaler.mean,
        "scaler_std": scaler.std,
        "feat_cols": feat_cols,
    }, path)
    if verbose:
        print(f"  oracle saved -> {path} | test acc: "
              f"{acc(model, torch.from_numpy(Xte_s), torch.from_numpy(yte))*100:.1f}%")
    return model, scaler, feat_cols


def acc(model, X, y):
    with torch.no_grad():
        pred = (model(X) > 0.5).float()
        return float((pred == y).float().mean())


def load_oracle(path=None):
    path = path or settings.ORACLE_PATH
    ckpt = torch.load(path, map_location="cpu", weights_only=False)
    model = OracleTransformer(ckpt["n_features"], ckpt["lookback"])
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    scaler = FeatureScaler()
    scaler.mean = ckpt["scaler_mean"]
    scaler.std = ckpt["scaler_std"]
    return model, scaler, ckpt["feat_cols"]


def predict_prob(model, scaler, feat_cols, window_np):
    """window_np: (lookback, F) raw feature matrix slice -> P(up) scalar."""
    window = np.asarray(window_np, dtype=np.float32)[np.newaxis, ...]
    x = scaler.transform(window).astype(np.float32)
    with torch.no_grad():
        p = model(torch.from_numpy(x)).item()
    return p


if __name__ == "__main__":
    from data.fetcher import load_multi_timeframe
    from features.regime import RegimeModel
    from features.microstructure import compute_feature_matrix
    from config import settings as s
    d = load_multi_timeframe(s.SYMBOLS[0])
    hmm = RegimeModel(); reg = hmm.fit_predict(d["df"])
    fmat = compute_feature_matrix(d["df"], d["macro"], hmm=hmm, hmm_regime=reg)
    model, scaler, feats = train_oracle(fmat, epochs=settings.EPOCHS)
    print(f"trained on {len(feats)} features")