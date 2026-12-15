"""PHASE 4: The Oracle Transformer (research). Train the win-probability model on
TRAINING data only, evaluate its out-of-sample P(win) on signal bars, then run the
raw NET walk-forward backtest under the Phase 14.2 hard constraints.

The Council-gated backtest variant was removed: the engine deliberately ignores
council/oracle gates (Phase 14.2 cleanup), so with/without comparisons were
degenerate. The Oracle remains as a research artifact and is evaluated standalone.

Oracle training uses the first walk-fold TRAIN window for each symbol so the ML model
never sees test data (respects no-full-sample-fitting discipline)."""

import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import time
import numpy as np
import torch

from rich.console import Console
from config import settings
from data.fetcher import load_multi_timeframe
from features.regime import RegimeModel
from features.microstructure import compute_feature_matrix
from features.indicators import atr
from strategies.daily_trend_5m_exec import generate_signals
from ml.transformer_model import OracleTransformer, FeatureScaler, split_70_15_15
from backtest.engine import WalkForwardBacktest


def _single_trade_r(fmat, atr_s, i, side):
    """Simulate one MR trade opened at bar i in `side` direction using the engine's
    exact exit logic (initial ATR stop, chandelier trail, time stop). Returns net R."""
    close = fmat["close"].values; high = fmat["high"].values
    low = fmat["low"].values; openp = fmat["open"].values
    entry = close[i] * (1 + side * settings.BASE_SLIPPAGE)
    atr_i = atr_s[i] if np.isfinite(atr_s[i]) else entry * 0.005
    init_stop = entry - settings.ATR_INIT_MULT * max(atr_i, entry * 0.003) if side == 1 \
        else entry + settings.ATR_INIT_MULT * max(atr_i, entry * 0.003)
    if abs(entry - init_stop) / entry < 0.003:
        return None, 0          # engine requires >=0.3% initial risk
    hh = high[i]; ll = low[i]
    for j in range(i + 1, len(close)):
        if side == 1:
            hh = max(hh, high[j]); chand = hh - settings.CHANDELIER_MULT * atr_s[j]
            stop = max(chand, init_stop); hit = low[j] <= stop; exit_px = min(stop, openp[j])
        else:
            ll = min(ll, low[j]); chand = ll + settings.CHANDELIER_MULT * atr_s[j]
            stop = min(chand, init_stop); hit = high[j] >= stop; exit_px = max(stop, openp[j])
        if hit or (j - i) >= settings.TIME_STOP:
            if not hit:
                exit_px = close[j]
            break
    gross = (exit_px - entry) / entry * side
    return gross - 2 * settings.FEE_RATE, j - i


def _trade_outcome_labels(fmat, sig):
    """Win/loss label for every generator signal bar (simulated via engine exit logic)."""
    atr_s = atr(fmat, settings.ATR_PERIOD).values
    bars, labels = [], []
    for i in range(settings.LOOKBACK + 5, len(fmat) - 5):
        s = sig["signal"].iloc[i]
        if s == 0:
            continue
        r, _ = _single_trade_r(fmat, atr_s, i, int(s))
        if r is None or not np.isfinite(r):
            continue
        bars.append(i); labels.append(float(r > 0))
    return bars, labels


def train_oracle_for_symbol(sym, path, epochs=80):
    """Train Oracle to predict TRADE WIN PROBABILITY (P(trade in signal direction wins)),
    strictly on the first fold TRAIN window of a symbol (no test leakage)."""
    d = load_multi_timeframe(sym)
    train_df = d["df"].iloc[:settings.WALK_TRAIN_CANDLES]
    hmm = RegimeModel(); reg = hmm.fit_predict(train_df)
    fmat = compute_feature_matrix(train_df, d["macro"], hmm=hmm, hmm_regime=reg)
    sig = generate_signals(fmat, regime_series=reg["regime"])
    bars, labels = _trade_outcome_labels(fmat, sig)
    print(f"[dim]oracle train: {len(labels)} signal bars, win base rate {np.mean(labels):.2f}[/]")

    lb = settings.LOOKBACK
    cols_all = [c for c in fmat.columns if c.startswith("f_") and c != "f_fwd_ret"]
    feat_cols = [c for c in cols_all if fmat[c].notna().mean() >= 0.95]
    Xall = fmat[feat_cols].values
    X, y = [], []
    for bi, i in enumerate(bars):
        win = Xall[i - lb + 1:i + 1]
        if np.isnan(win).any():
            continue
        X.append(win); y.append(labels[bi])
    X = np.array(X, dtype=np.float32); y = np.array(y, dtype=np.float32)
    (Xtr, ytr), (Xv, yv), _ = split_70_15_15(X, y, purge=settings.LOOKBACK - 1)
    torch.manual_seed(42)
    scaler = FeatureScaler(); scaler.fit(Xtr.reshape(-1, Xtr.shape[2]))
    Xtr_s = scaler.transform(Xtr).reshape(Xtr.shape).astype(np.float32)
    Xv_s = scaler.transform(Xv).reshape(Xv.shape).astype(np.float32)
    model = OracleTransformer(X.shape[2], lookback=X.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=1e-3, weight_decay=1e-4)
    crit = torch.nn.BCELoss()
    Xtr_t = torch.from_numpy(Xtr_s); ytr_t = torch.from_numpy(ytr)
    Xv_t = torch.from_numpy(Xv_s); yv_t = torch.from_numpy(yv)
    best_val = float("inf"); best_state = None; no_imp = 0
    for ep in range(1, epochs + 1):
        model.train(); perm = torch.randperm(len(Xtr_t)); bsz = 128; run = 0.0; nb = 0
        for s0 in range(0, len(perm), bsz):
            idx = perm[s0:s0 + bsz]; xb, yb = Xtr_t[idx], ytr_t[idx]
            opt.zero_grad(); out = model(xb); loss = crit(out, yb)
            loss.backward(); opt.step(); run += loss.item(); nb += 1
        model.eval()
        with torch.no_grad():
            vloss = crit(model(Xv_t), yv_t).item()
        if vloss < best_val - 1e-4:
            best_val = vloss; best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}; no_imp = 0
        else:
            no_imp += 1
        if no_imp >= 10:
            break
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "n_features": X.shape[2], "lookback": X.shape[1],
                "scaler_mean": scaler.mean, "scaler_std": scaler.std, "feat_cols": feat_cols}, path)
    return model, scaler, feat_cols


console = Console()
torch.set_num_threads(4)


class WindowPredictor:
    """Builds the causal settings.LOOKBACK-bar feature window ending at ms.i and queries the Oracle."""
    def __init__(self, model, scaler, feat_cols, lookback):
        self.model = model
        self.scaler = scaler
        self.feat_cols = feat_cols
        self.lookback = lookback

    def __call__(self, ms):
        i = ms.i
        fmat = ms.fmat
        if i < self.lookback - 1:
            return 0.5
        win = fmat[self.feat_cols].iloc[i - self.lookback + 1:i + 1].values.astype(np.float32)
        if np.isnan(win).all():
            return 0.5
        x = self.scaler.transform(win).reshape(1, self.lookback, -1).astype(np.float32)
        with torch.no_grad():
            p = self.model(torch.from_numpy(x)).item()
        return float(p)


def main():
    console.print("[bold cyan]=== PHASE 4 | ORACLE TRANSFORMER (research) ===[/]")
    t0 = time.time()

    # ---- train oracle on the first fold train window (train-only, no test leakage) ----
    oracle_path = settings.ORACLE_PATH
    model, scaler, feat_cols = train_oracle_for_symbol(settings.SYMBOLS[0], oracle_path)
    console.print(f"[green]Oracle trained on {settings.SYMBOLS[0]} train window -> {oracle_path}[/]")
    predictor = WindowPredictor(model, scaler, feat_cols, settings.LOOKBACK)

    # ---- evaluate Oracle P(win) on the last 10k-bar out-of-sample window ----
    console.print("[bold]Evaluating Oracle P(win) on last-10k OOS signal bars...[/]")
    for sym in settings.SYMBOLS:
        d = load_multi_timeframe(sym)
        win = d["df"].iloc[-10000:]
        fmat = compute_feature_matrix(win, d["macro"])
        sig = generate_signals(fmat, regime_series=None)
        bars, labels = _trade_outcome_labels(fmat, sig)
        used = []
        for bi, i in enumerate(bars):
            ms = type("MS", (), {"fmat": fmat, "i": i})()
            p = predictor(ms)
            if np.isfinite(p):
                used.append((labels[bi], p))
        if not used:
            console.print(f"[dim]{sym}: no valid signal bars[/]")
            continue
        ps = np.array([p for _, p in used])
        win_all = np.array([l for l, _ in used])
        veto = ps < settings.ML_MIN_P
        approve_win = win_all[~veto].mean() if (~veto).any() else float("nan")
        veto_win = win_all[veto].mean() if veto.any() else float("nan")
        console.print(f"{sym}: n={len(ps)} approved={int((~veto).sum())} vetoed={int(veto.sum())} "
                      f"P(win) mean={ps.mean():.3f} max={ps.max():.3f} "
                      f"approved_win={approve_win:.3f} vetoed_win={veto_win:.3f}")

    # ---- raw NET walk-forward (Phase 14.2 hard constraints active, no council) ----
    console.print("[bold]Running raw NET walk-forward (no council; constraints active)...[/]")
    bt = WalkForwardBacktest(symbols=settings.SYMBOLS, data_cache=True, fee_rate=settings.FEE_RATE)
    res = bt.run(progress=lambda m: console.print(f"[dim]{m}[/]"))
    m = res.metrics()
    console.print(f"[green]NET raw: {m['trades']} trades, {m['total_return_pct']}% return, "
                  f"PF {m['profit_factor']}, win {m['win_rate_pct']}%, "
                  f"maxDD {m['max_drawdown_pct']}%[/]")
    if res.halted:
        console.print(f"[red]HALTED: {res.halt_cause}[/]")
    console.print(f"[dim]Elapsed {time.time()-t0:.1f}s[/]")


if __name__ == "__main__":
    main()