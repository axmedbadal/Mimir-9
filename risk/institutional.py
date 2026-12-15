"""MIMIR-9: THE SHIELD - institutional risk infrastructure.

  * Position sizing  : Ralph Vince Optimal F (robust to non-normal return distributions).
  * Dynamic stops    : ATR(14)*2.0 widened by the HMM vol multiplier.
  * Correlation limit: rolling 50-period correlation between open positions; reject > 0.7.
  * Circuit breakers : -3% daily halt, -12% max drawdown total shutdown.
  * Slippage model   : base 0.05% + (order size / 1-min volume) * 0.1%.
"""

import numpy as np
import pandas as pd

import os.path
import sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import settings


def atr_multiplier(regime):
    """Volatility multiplier used to widen stops in HIGH_VOL regime."""
    return 1.6 if regime == "HIGH_VOL" else 1.0


def dynamic_stop(atr_value, regime, base=2.0):
    """Return stop distance (in price) = ATR * 2.0 * HMM vol multiplier."""
    return atr_value * base * atr_multiplier(regime)


def optimal_f(trade_r_multiples, n_grid=200):
    """Ralph Vince Optimal F (1-D numeric optimum of geometric growth of R-distribution).
    trade_r_multiples: sequence of realized R-multiples. Returns optimal f in [0,1]."""
    r = np.asarray(trade_r_multiples, dtype=float)
    r = r[np.isfinite(r)]
    if len(r) < 10:
        return 0.01
    worst = max(0.0, -float(r.min()))
    if worst < 1e-9:
        return 0.5 if np.any(r > 0.0) else 0.0
    f_star = 0.0
    best = 0.0  # log terminal wealth at f=0; losing systems must not force a bet
    for f in np.linspace(0.01, 1.0, n_grid):
        hpr = 1.0 + f * (r / worst)   # scaled HPR
        if (hpr <= 0).any():
            continue
        log_twr = np.log(hpr).sum()
        if log_twr > best:
            best = log_twr
            f_star = f
    # risk-effective (half-optimal) sizing to avoid tail over-betting
    return max(0.0, min(0.5, f_star * 0.5))


def slippage(order_units, minute_volume, base=settings.BASE_SLIPPAGE,
             penalty=settings.SLIPPAGE_VOL_PENALTY, cap=0.01):
    vol = max(float(minute_volume), 1e-9)
    return min(base + (order_units / vol) * penalty, cap)


class RiskManager:
    """Tracks portfolio heat, correlation and circuit breakers across open positions."""

    def __init__(self, equity, daily_limit=settings.DAILY_HALT,
                 max_dd_limit=settings.MAX_DRAWDOWN_HALT,
                 corr_limit=settings.CORRELATION_LIMIT):
        self.start_equity = equity
        self.daily_limit = daily_limit
        self.max_dd_limit = max_dd_limit
        self.corr_limit = corr_limit
        self.day_open_equity = equity
        self.current_day = None
        self.peak_equity = equity
        self._daily_halted = False
        self._max_dd_halted = False
        self.open_positions = []       # dicts: {symbol, side, units, entry_price, prices[]}

    def on_tick(self, equity, day, positions_now):
        self.open_positions = positions_now
        if self.current_day is None:
            self.current_day = day
        elif day != self.current_day:
            self.current_day = day
            self.day_open_equity = equity
            self._daily_halted = False
        self.peak_equity = max(self.peak_equity, equity)
        day_ret = (equity - self.day_open_equity) / self.day_open_equity
        dd = (equity - self.peak_equity) / self.peak_equity
        if self._max_dd_halted or dd <= self.max_dd_limit:
            self._max_dd_halted = True
            self.halt_cause = f"max drawdown shutdown dd={dd*100:.2f}%"
            return True
        if self._daily_halted or day_ret <= self.daily_limit:
            self._daily_halted = True
            self.halt_cause = f"daily halt day_ret={day_ret*100:.2f}%"
            return True
        self.halt_cause = None
        return False

    def check_correlation(self, candidate_symbol, candidate_price_series_end):
        """Veto if adding `candidate_symbol` pushes pairwise correlation with any OPEN
        position above the limit (uses rolling 50-period returns held in open_positions)."""
        if not self.open_positions:
            return False
        cand_ret = pd.Series(candidate_price_series_end).pct_change().dropna()
        for pos in self.open_positions:
            if pos["symbol"] == candidate_symbol:
                continue
            oth_ret = pd.Series(pos.get("returns", [])).pct_change().dropna()
            n = min(len(cand_ret), len(oth_ret), 50)
            if n < 20:
                continue
            c = np.corrcoef(cand_ret.iloc[-n:], oth_ret.iloc[-n:])[0, 1]
            if c > self.corr_limit:
                return True
        return False

    def size_position(self, equity, trade_r_history, regime, initial_risk_pct):
        if not np.isfinite(equity) or not np.isfinite(initial_risk_pct):
            return 0.0
        if equity <= 0.0 or initial_risk_pct <= 0.0:
            return 0.0
        f = optimal_f(trade_r_history)
        base_alloc = equity * f
        # Cap the notional at the allocation that risks 5% of equity at the stop.
        alloc = min(base_alloc, equity * 0.05 / initial_risk_pct)
        return max(alloc, 0.0)


if __name__ == "__main__":
    # smoke test
    rng = np.random.RandomState(7)
    r = rng.normal(0.1, 1.2, 300)  # realistic R-distribution (heavy tails present)
    f_opt = optimal_f(r)
    print(f"Optimal F on synthetic R-history: {f_opt:.3f}")
    rm = RiskManager(100_000)
    eq = 100_000
    halted = False
    for t in range(500):
        eq *= (1 + rng.normal(0, 0.004))
        halted = rm.on_tick(eq, "day", [])
    print(f"Drawdown limit: {rm.max_dd_limit*100}% | halt triggered: {halted} | final equity {eq:.2f}")
    print("Slippage(100 units, 50 vol):", round(slippage(100, 50), 5))