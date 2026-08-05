"""PHASE 1 test: prove HMM regime detection + 25+ feature matrix on REAL BTC data."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rich.console import Console
from config import settings
from data.fetcher import load_multi_timeframe, fetch_funding_rates, fetch_open_interest
from features.regime import RegimeModel
from features.microstructure import compute_feature_matrix, feature_columns

console = Console()


def main():
    sym = settings.SYMBOLS[0]
    console.print(f"[bold cyan]=== PHASE 1 TEST | {sym} 5m REAL DATA ===[/]")
    data = load_multi_timeframe(sym)
    df = data["df"]
    console.print(f"[green]Real 5m candles fetched:[/] {len(df):,}  ({df.index[0]} -> {df.index[-1]})")

    # HMM
    hmm = RegimeModel()
    reg = hmm.fit_predict(df)
    vc = reg["regime"].value_counts()
    console.print(f"[yellow]HMM Regime distribution:[/] HIGH_VOL={vc.get('HIGH_VOL',0)} ({100*vc.get('HIGH_VOL',0)/len(reg):.1f}%)  LOW_VOL={vc.get('LOW_VOL',0)}")
    console.print(f"[yellow]P(high vol) samples (tail):[/] {reg['p_highvol'].tail(5).round(3).tolist()}")

    # funding / OI (best effort, can be None)
    fr = fetch_funding_rates(sym)
    oi = fetch_open_interest(sym)
    console.print(f"[magenta]Funding fetched:[/] {fr is not None} | Open Interest fetched: {oi is not None}")

    # Build matrix
    fmat = compute_feature_matrix(df, data["macro"], funding=fr, open_interest=oi, hmm=hmm, hmm_regime=reg)
    feats = feature_columns(fmat)
    console.print(f"\n[bold green]Feature matrix:[/] shape={fmat.shape}  n_features={len(feats)}")

    # NaN audit per column (admit warm-up NaNs but flag columns >20% NaN)
    na_frac = fmat[feats].isna().mean()
    bad = na_frac[na_frac > 0.2]
    if len(bad):
        console.print(f"[red]WARNING columns >20% NaN:[/] {bad.to_dict()}")
    else:
        console.print("[green]No feature has >20% NaN (only warm-up NaNs).[/]")

    console.print("\n[bold]Feature columns:[/]")
    print(", ".join(feats))

    console.print("\n[bold]Tail of raw df (last 3 rows, 5 key cols):[/]")
    print(fmat[["close","f_rsi_14","f_zscore","f_regime_highvol_proba","f_macro_trend"]].tail(3).round(4))

    assert len(feats) >= 25, f"Need 25+ features, got {len(feats)}"
    assert sum(fmat["f_regime_highvol"].notna()) > 0, "HMM features missing"
    console.print("\n[bold green]PHASE 1 OK: regime detection + 25+ feature matrix proven on real data.[/]")


if __name__ == "__main__":
    main()