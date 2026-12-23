"""MIMIR-9: Brutal walk-forward backtest engine.

Discipline:
  * NO full-sample fitting. The active Phase 11 pipeline does not use the HMM
    (its features were removed from the active feature matrix); HMM fitting is
    no longer performed here (kept only in legacy research code).
  * Every indicator at bar i uses data <= i (causal rolling, including the
    daily macro alignment in features/microstructure.py). Signals evaluated on
    bar i data, filled at the bar i close => no look-ahead.
  * Trailing-stop excursions use the prior-bar HH/LL for the stop tested on
    the current bar (the current bar updates the excursion only after the
    exit test), avoiding same-bar look-ahead.
  * Entry: close[i] * (1 +/- slippage). Exit: chandelier stop or close.
  * Fees (taker 0.1%/side) + slippage model applied to EVERY trade.
  * Results reported EXACTLY as computed - no cosmetic padding.
"""

import numpy as np
import pandas as pd
import uuid
import json
import re

from config import settings
from features.microstructure import compute_feature_matrix
from strategies.daily_trend_5m_exec import generate_signals
from strategies.execution_rules import (
    initial_stop as calc_initial_stop,
    scale_out_target, effective_stop, stop_breached, target_reached,
)
from features.indicators import atr
from risk.research_filters import funding_blocked_indices, resolve_filter_config


def _minutes_per_candle():
    """Minutes per primary candle from settings.TIMEFRAME (e.g. '1h' -> 60)."""
    m = re.fullmatch(r"(\d+)([smhd])", settings.TIMEFRAME)
    if not m:
        raise ValueError(f"Unsupported TIMEFRAME: {settings.TIMEFRAME!r}")
    mult = {"s": 1 / 60, "m": 1, "h": 60, "d": 1440}[m.group(2)]
    return int(m.group(1)) * mult

CHANDELIER_PERIOD = settings.CHANDELIER_PERIOD
CHANDELIER_MULT = settings.CHANDELIER_MULT


class Trade:
    __slots__ = ("symbol", "side", "entry_time", "exit_time", "entry_price",
                 "exit_price", "pnl_pct", "pnl_usd", "r_multiple",
                 "hold_candles", "exit_reason", "council_score", "ml_prob",
                 "signal_id", "entry_features_json", "entry_regime",
                 "council_votes_json", "entry_idx", "exit_idx",
                 "partial_taken", "partial_price", "partial_qty",
                 "partial_pnl_usd")

    def __init__(self, **kw):
        for k in self.__slots__:
            setattr(self, k, kw.get(k))


def slippage_model(order_units, bar_volume_1m, base=settings.BASE_SLIPPAGE,
                   penalty=settings.SLIPPAGE_VOL_PENALTY, cap=0.01):
    units = abs(float(order_units))
    volume = float(bar_volume_1m)
    if not np.isfinite(units) or not np.isfinite(volume) or volume < 0:
        raise ValueError("slippage inputs must be finite with non-negative volume")
    return min(base + (units / max(volume, 1e-9)) * penalty, cap)


class WalkForwardBacktest:
    def __init__(self, symbols=None, capital=settings.INITIAL_CAPITAL,
                 fee_rate=settings.FEE_RATE, allow_short=True,
                 train_candles=settings.WALK_TRAIN_CANDLES,
                 test_candles=settings.WALK_TEST_CANDLES,
                 step_candles=settings.WALK_STEP_CANDLES,
                 position_fraction=0.5, data_cache=True,
                 council=None, oracle=None, ml_min_p=settings.ML_MIN_P,
                 exit_cfg=None, research_filter=None, funding_data=None):
        """Raw-signal walk-forward engine.

        ``council`` / ``oracle`` / ``ml_min_p`` are accepted only for API
        compatibility with legacy research scripts and are deliberately IGNORED:
        the active pipeline runs pure Phase 11 signals with no agent or ML gating.

        ``research_filter`` is an optional Phase 16 filter config override (see
        ``risk.research_filters.resolve_filter_config``); when omitted the
        settings-based config is used and defaults to disabled.  ``funding_data``
        optionally injects real funding-rate history for tests/offline replays.
        """
        self.symbols = symbols or settings.SYMBOLS
        if capital <= 0 or not np.isfinite(capital):
            raise ValueError("capital must be positive and finite")
        if fee_rate < 0 or not np.isfinite(fee_rate):
            raise ValueError("fee_rate must be finite and non-negative")
        if not (0 < position_fraction <= 1):
            raise ValueError("position_fraction must be in (0, 1]")
        if train_candles <= 0 or test_candles <= 0 or step_candles <= 0:
            raise ValueError("walk-forward candle counts must be positive")
        if step_candles < test_candles:
            raise ValueError("step_candles must be >= test_candles to avoid overlapping folds")
        self.capital = capital
        self.fee_rate = fee_rate
        self.allow_short = allow_short
        self.train_candles = train_candles
        self.test_candles = test_candles
        self.step_candles = step_candles
        self.position_fraction = position_fraction
        self.data_cache = data_cache
        self.exit_cfg = exit_cfg          # e.g. {"sl_atr":1.5,"tp_atr":2.0,"time_stop":24}
        self.research_filter = resolve_filter_config(research_filter)
        self.funding_data = funding_data or {}
        self.filter_blocked = {s: 0 for s in self.symbols}
        self.halted = False
        self.halt_cause = None

    # ------------------------------------------------------------------ data
    def _load(self):
        from data.fetcher import load_multi_timeframe
        data = {}
        for sym in self.symbols:
            data[sym] = load_multi_timeframe(sym, cache=self.data_cache)
        return data

    def _load_funding(self, data):
        """Load real settled funding history for the Phase 16 guard.

        Returns {symbol: Series(fundingRate, index=UTC ts)}.  Missing history
        is skipped and the filter fails open for that symbol (an endpoint
        outage must not silently change the strategy into a halt).
        """
        if not (self.research_filter.get("enabled")
                and self.research_filter.get("funding_enabled")):
            return {}
        raw = None
        if self.funding_data:
            raw = dict(self.funding_data)
        else:
            starts = [data[s]["df"].index.min() for s in self.symbols
                      if len(data[s]["df"])]
            ends = [data[s]["df"].index.max() for s in self.symbols
                    if len(data[s]["df"])]
            if not starts or not ends:
                return {}
            start_ms = int(min(starts).timestamp() * 1000) - 86400 * 1000
            end_ms = int(max(ends).timestamp() * 1000)
            try:
                from data.fetcher import fetch_funding_history
            except Exception:
                return {}
            raw = {}
            for sym in self.symbols:
                try:
                    raw[sym] = fetch_funding_history(
                        sym, start_ms=start_ms, end_ms=end_ms)
                except Exception as e:
                    print(f"[backtest] funding history unavailable for {sym}: "
                          f"{type(e).__name__} {str(e)[:120]}")
        out = {}
        for sym, frame in (raw or {}).items():
            series = None
            if isinstance(frame, pd.DataFrame) and "fundingRate" in frame.columns:
                if len(frame):
                    series = pd.Series(
                        pd.to_numeric(frame["fundingRate"], errors="coerce").values,
                        index=pd.to_datetime(frame.index, utc=True), dtype=float)
            elif isinstance(frame, pd.Series):
                series = pd.to_numeric(frame, errors="coerce").astype(float)
                try:
                    series.index = pd.to_datetime(series.index, utc=True)
                except Exception:
                    series = None
            if series is not None:
                series = series.dropna().sort_index()
                if len(series):
                    out[sym] = series
        return out

    def _folds(self, total_len):
        """Return list of (train_start, test_start, test_end) for this instance."""
        folds = []
        start = 0
        while start + self.train_candles + self.test_candles <= total_len:
            folds.append((start, start + self.train_candles,
                          start + self.train_candles + self.test_candles))
            start += self.step_candles
        return folds

    # ------------------------------------------------------------ simulation
    def _simulate_symbol(self, fmat, sig, sub_capital, symbol, equity_rec, trades,
                         skip_entries=None):
        """Trade one symbol's test-window frame. Correct SPOT accounting with signed
        units (+long/-short), compounding, fees + slippage on every trade, Chandelier
        trailing stop bounded by an ATR initial risk stop.

        ``skip_entries``: optional set of bar indices (relative to ``fmat``) that
        must NOT be entered - used by the portfolio constraint pass (max concurrent
        positions + correlation veto).
        """
        skip_entries = skip_entries or set()
        close = fmat["close"]
        openp = fmat["open"]
        low = fmat["low"]
        high = fmat["high"]
        volume = fmat["volume"]
        index = fmat.index

        atr_series = atr(fmat, settings.ATR_PERIOD)
        # Phase 11: exits sized on the DAILY ATR (f_macro_atr14, ffill'd down to
        # the 5M grid) instead of the execution-chart ATR, so the daily trend has
        # room to breathe.
        if self.exit_cfg is not None and self.exit_cfg.get("atr_col"):
            if self.exit_cfg["atr_col"] in fmat.columns:
                atr_series = fmat[self.exit_cfg["atr_col"]]

        cash = sub_capital
        units = 0.0
        side = 0
        entry_price = 0.0
        entry_idx = 0
        initial_stop = 0.0
        entry_hh = 0.0
        entry_ll = 0.0
        entry_atr = 0.0
        entry_sl_mult = 0.0
        atr_mult = settings.ATR_INIT_MULT  # initial risk: ATR * atr_mult (spec risk stage)
        scale_target = 0.0
        partial_taken = False
        partial_pnl_usd = 0.0
        partial_exit_price = None
        partial_qty = 0.0

        def equity_now(px):
            return cash + units * px

        for i in range(len(fmat)):
            ts = index[i]
            sig_i = sig["signal"].iloc[i]
            px = close.iloc[i]
            vol_1m = volume.iloc[i] / max(_minutes_per_candle(), 1.0)
            exited_this_bar = False

            # ---------- manage existing position ----------
            if units != 0 and side != 0:
                exit_price = None
                reason = None
                time_stop = self.exit_cfg.get("time_stop") if self.exit_cfg is not None else settings.TIME_STOP
                time_hit = (time_stop is not None) and ((i - entry_idx) >= time_stop)
                if self.exit_cfg is not None and "trail_atr" in self.exit_cfg:
                    # Unified Phase 11/14 execution model on the DAILY ATR:
                    # initial SL = entry -/+ sl_mult x Daily ATR; 50% scale-out
                    # at entry +/- sl_mult x Daily ATR moves the stop to
                    # breakeven; the runner trails trail_atr x Daily ATR behind
                    # the post-entry extreme once be_atr x Daily ATR in favor,
                    # never worse than the initial stop / breakeven.  Stops are
                    # tested BEFORE the target each bar (stop-first conservative
                    # fill); bar i's high/low update the extreme only AFTER the
                    # exit checks so the same bar cannot rewind/fill its own
                    # wick (no same-bar look-ahead).
                    atr_i = atr_series.iloc[i] if np.isfinite(atr_series.iloc[i]) else entry_atr
                    extreme = entry_hh if side == 1 else entry_ll
                    stop = effective_stop(
                        side, entry_price, initial_stop, extreme, atr_i,
                        partial_taken=partial_taken,
                        trail_atr=self.exit_cfg["trail_atr"],
                        activate_atr=self.exit_cfg.get(
                            "be_atr", settings.EXEC_TRAIL_ACTIVATE_ATR))
                    if stop_breached(side, low.iloc[i], high.iloc[i], stop):
                        exit_price = (min(stop, openp.iloc[i]) if side == 1
                                      else max(stop, openp.iloc[i]))
                        reason = "trailing_stop"
                    if (exit_price is None and not partial_taken
                            and scale_target > 0.0
                            and target_reached(side, low.iloc[i], high.iloc[i],
                                               scale_target)):
                        if side == 1:
                            raw_partial = max(scale_target, openp.iloc[i])
                        else:
                            raw_partial = min(scale_target, openp.iloc[i])
                        part_qty = abs(units) * float(
                            self.exit_cfg.get("scale_out_fraction",
                                              settings.EXEC_SCALE_OUT_FRACTION))
                        if part_qty > 0.0:
                            part_slip = slippage_model(part_qty, vol_1m)
                            part_fill = raw_partial * (1.0 - side * part_slip)
                            part_notional = part_qty * part_fill
                            part_fee = part_notional * self.fee_rate
                            if side == 1:
                                cash += part_notional - part_fee
                            else:
                                cash -= part_notional + part_fee
                            units -= side * part_qty
                            partial_pnl_usd = (
                                side * (part_fill - entry_price) * part_qty
                                - part_fee)
                            partial_exit_price = part_fill
                            partial_qty = part_qty
                            partial_taken = True
                    if exit_price is None and time_hit:
                        exit_price = px
                        reason = "time_stop"
                    # Phase 11: hold as long as the DAILY regime is intact; exit at
                    # the close of the first bar where the daily regime flips against
                    # the position (long needs bullish, short needs bearish).
                    if exit_price is None and self.exit_cfg is not None and self.exit_cfg.get("regime_col"):
                        reg_col = self.exit_cfg["regime_col"]
                        if reg_col in fmat.columns:
                            reg_i = fmat[reg_col].iloc[i]
                            if np.isfinite(reg_i):
                                if side == 1 and reg_i < 0.5:
                                    exit_price = px
                                    reason = "regime_exit"
                                elif side == -1 and reg_i >= 0.5:
                                    exit_price = px
                                    reason = "regime_exit"
                    if exit_price is None and i > entry_idx:
                        entry_hh = max(entry_hh, high.iloc[i])
                        entry_ll = min(entry_ll, low.iloc[i])
                elif self.exit_cfg is not None:                    # fixed SL/TP anchored to entry-bar ATR + time stop
                    sl_dist = entry_sl_mult * entry_atr
                    tp_atr = self.exit_cfg.get("tp_atr")
                    tp_dist = tp_atr * entry_atr if tp_atr is not None else None
                    if side == 1:
                        sl_lvl = entry_price - sl_dist
                        hit_sl = low.iloc[i] <= sl_lvl
                        hit_tp = tp_dist is not None and high.iloc[i] >= entry_price + tp_dist
                        if hit_sl:
                            exit_price = sl_lvl if openp.iloc[i] > sl_lvl else openp.iloc[i]
                            reason = "stop_loss"
                        elif hit_tp:
                            tp_lvl = entry_price + tp_dist
                            exit_price = tp_lvl if openp.iloc[i] < tp_lvl else openp.iloc[i]
                            reason = "take_profit"
                    else:
                        sl_lvl = entry_price + sl_dist
                        hit_sl = high.iloc[i] >= sl_lvl
                        hit_tp = tp_dist is not None and low.iloc[i] <= entry_price - tp_dist
                        if hit_sl:
                            exit_price = sl_lvl if openp.iloc[i] < sl_lvl else openp.iloc[i]
                            reason = "stop_loss"
                        elif hit_tp:
                            tp_lvl = entry_price - tp_dist
                            exit_price = tp_lvl if openp.iloc[i] > tp_lvl else openp.iloc[i]
                            reason = "take_profit"
                    if exit_price is None and time_hit:
                        exit_price = px
                        reason = "time_stop"
                else:
                    # trailing chandelier anchored to the trade's own excursion
                    # through the PRIOR bar; current bar updates HH/LL after the
                    # exit test (no same-bar look-ahead).
                    atr_i = atr_series.iloc[i] if np.isfinite(atr_series.iloc[i]) else 0.0
                    if side == 1:
                        chand = entry_hh - CHANDELIER_MULT * atr_i
                        stop = max(chand, initial_stop)   # never worse than initial risk
                    else:
                        chand = entry_ll + CHANDELIER_MULT * atr_i
                        stop = min(chand, initial_stop)
                    if ((side == 1 and low.iloc[i] <= stop) or
                            (side == -1 and high.iloc[i] >= stop)):
                        if stop > 0:
                            exit_price = min(stop, openp.iloc[i]) if side == 1 else max(stop, openp.iloc[i])
                            reason = "chandelier"
                    elif (i - entry_idx) >= settings.TIME_STOP:
                        exit_price = px
                        reason = "time_stop"
                    if exit_price is None and i > entry_idx:
                        entry_hh = max(entry_hh, high.iloc[i])
                        entry_ll = min(entry_ll, low.iloc[i])
                if exit_price is None and i == len(fmat) - 1:
                    exit_price = px
                    reason = "end_of_window"
                if exit_price is not None:
                    remaining_abs = abs(units)
                    slip = slippage_model(remaining_abs, vol_1m)
                    exit_px = exit_price * (1 - side * slip)
                    qty = remaining_abs * exit_px
                    exit_fee = qty * self.fee_rate
                    if side == 1:      # long: sell inventory
                        cash += qty - exit_fee
                    else:              # short: buy back
                        cash -= qty + exit_fee
                    final_leg_pnl = (side * (exit_px - entry_price) * remaining_abs
                                     - exit_fee)
                    trade_pnl_usd = final_leg_pnl + partial_pnl_usd - entry_fee
                    net_pct = trade_pnl_usd / entry_notional * 100.0
                    risk_pct = abs(entry_price - initial_stop) / entry_price
                    r_mult = (net_pct / 100.0) / risk_pct if risk_pct > 0 else 0.0
                    trades.append(Trade(
                        symbol=symbol, side=side,
                        entry_time=index[entry_idx], exit_time=ts,
                        entry_price=entry_price, exit_price=exit_px,
                        pnl_pct=net_pct, pnl_usd=trade_pnl_usd,
                        r_multiple=r_mult, hold_candles=i - entry_idx,
                        exit_reason=reason, council_score=None,
                        ml_prob=None, signal_id=entry_signal_id,
                        entry_features_json=entry_features_json,
                        entry_regime=entry_regime,
                        council_votes_json="[]",
                        entry_idx=entry_idx, exit_idx=i,
                        partial_taken=bool(partial_taken),
                        partial_price=partial_exit_price,
                        partial_qty=partial_qty if partial_taken else None,
                        partial_pnl_usd=(partial_pnl_usd if partial_taken else 0.0)))
                    units = 0.0
                    side = 0
                    scale_target = 0.0
                    partial_taken = False
                    partial_pnl_usd = 0.0
                    partial_exit_price = None
                    partial_qty = 0.0
                    exited_this_bar = True

            # ---------- new entry ----------
            if (units == 0 and not exited_this_bar and sig_i != 0
                    and i not in skip_entries and i < len(fmat) - 1):
                new_side = int(sig_i)
                base = equity_now(px)
                if (new_side != -1 or self.allow_short) and base > 0.0 and np.isfinite(px) and px > 0.0:
                    notional = base * self.position_fraction
                    # Size entry slippage with the order actually being placed.
                    slip = slippage_model(notional / px, vol_1m)
                    entry_px = px * (1 + new_side * slip)
                    atr_i = atr_series.iloc[i] if np.isfinite(atr_series.iloc[i]) else 0.0
                    if self.exit_cfg is not None:
                        # fixed SL/TP: initial stop IS the stop-loss level (risk = sl_atr * ATR)
                        sl_mult = self.exit_cfg.get("sl_atr", settings.EXEC_SL_DAILY_ATR)
                        sl_mult_col = self.exit_cfg.get("sl_atr_col")
                        if sl_mult_col and sl_mult_col in fmat.columns:
                            v = fmat[sl_mult_col].iloc[i]
                            if np.isfinite(v) and v > 0:
                                sl_mult = float(v)
                        entry_atr = max(atr_i, entry_px * 0.001)
                        entry_sl_mult = sl_mult
                        init_stop = calc_initial_stop(
                            entry_px, new_side, entry_atr, sl_mult)
                        if "trail_atr" in self.exit_cfg:
                            scale_target = scale_out_target(
                                entry_px, new_side, entry_atr, sl_mult)
                        else:
                            scale_target = 0.0
                    elif new_side == 1:
                        init_stop = entry_px - atr_mult * max(atr_i, entry_px * 0.003)
                        entry_sl_mult = atr_mult
                        scale_target = 0.0
                    else:
                        init_stop = entry_px + atr_mult * max(atr_i, entry_px * 0.003)
                        entry_sl_mult = atr_mult
                        scale_target = 0.0
                    risk_pct = abs(entry_px - init_stop) / entry_px
                    if risk_pct >= 0.003:  # require at least 0.3% initial risk
                        u = notional / entry_px
                        entry_fee = notional * self.fee_rate
                        if new_side == 1:      # long: buy inventory
                            cash -= notional + entry_fee
                            units = u
                        else:                  # short: sell to open
                            cash += notional - entry_fee
                            units = -u
                        side = new_side
                        entry_price = entry_px
                        entry_idx = i
                        initial_stop = init_stop
                        entry_hh = entry_px
                        entry_ll = entry_px
                        entry_notional = notional
                        partial_taken = False
                        partial_pnl_usd = 0.0
                        partial_exit_price = None
                        partial_qty = 0.0
                        # metadata for tracking DB
                        entry_signal_id = uuid.uuid4().hex
                        if "f_daily_regime" in fmat.columns:
                            reg_val = fmat["f_daily_regime"].iloc[i]
                            entry_regime = (("BULL" if reg_val > 0.5 else "BEAR")
                                            if np.isfinite(reg_val) else None)
                        else:
                            entry_regime = None
                        feats = {c: (None if pd.isna(fmat.iloc[i][c]) else float(fmat.iloc[i][c]))
                                 for c in fmat.columns if c.startswith("f_") and c != "f_fwd_ret"}
                        entry_features_json = json.dumps(feats)

            # equity mark
            eq = equity_now(px)
            equity_rec[ts] = eq

    # ------------------------------------------------- portfolio constraints
    def _corr_at(self, logret_df, a, b, idx_ts):
        """Rolling CORR_RETURN_WINDOW Pearson correlation of 5m log-returns between
        two symbols, ending at (and including) timestamp ``idx_ts``. Strictly causal.
        Returns None when there are fewer than 10 overlapping observations."""
        try:
            pos = logret_df.index.get_loc(idx_ts)
        except KeyError:
            return None
        if pos < settings.CORR_RETURN_WINDOW - 1:
            return None
        w = logret_df.iloc[pos - settings.CORR_RETURN_WINDOW + 1:pos + 1][[a, b]].dropna()
        if len(w) < 10:
            return None
        c = float(w[a].corr(w[b]))
        return c if np.isfinite(c) else None

    def _apply_portfolio_constraints(self, trades_by_sym, logret_df):
        """Decide which candidate entries survive:
          1. MAX_CONCURRENT_POSITIONS (hard cap on simultaneous positions)
          2. correlation exposure vs every currently open symbol

        Returns {symbol: set(entry_idx)} of entries to reject. Rejections cover the
        candidate's whole holding period so a persistent signal cannot bypass a
        veto on the next bar. Timestamps, not per-symbol row offsets, define overlap."""
        rejected = {}
        open_until = {}                       # symbol -> (exit_time, side)
        events = []
        for sym, trs in trades_by_sym.items():
            for tr in trs:
                events.append((tr.entry_time, sym, tr))
        events.sort(key=lambda e: (e[0], e[1]))
        for entry_time, sym, tr in events:
            for s in list(open_until.keys()):      # release closed positions first
                if open_until[s][0] <= entry_time:
                    del open_until[s]
            if sym in open_until:
                continue
            reject = False
            if len(open_until) >= settings.MAX_CONCURRENT_POSITIONS:
                reject = True
            else:
                for other, (_, other_side) in open_until.items():
                    c = self._corr_at(logret_df, sym, other, entry_time)
                    # Same-direction correlated exposure adds risk; opposite
                    # directions are a partial hedge and should not be vetoed.
                    if c is not None and c * tr.side * other_side > settings.CORRELATION_VETO_THRESHOLD:
                        reject = True
                        break
            if reject:
                rejected.setdefault(sym, set()).update(range(tr.entry_idx, tr.exit_idx + 1))
                continue
            open_until[sym] = (tr.exit_time, tr.side)
        return rejected

    # ------------------------------------------------------------ orchestrator
    def run(self, progress=None):
        data = self._load()
        funding_series = self._load_funding(data)
        self.filter_blocked = {s: 0 for s in self.symbols}
        results_trades = []
        equity_frames = []

        # running capital carried across folds so the equity curve compounds honestly
        running_capital = self.capital
        peak_equity = self.capital
        lengths = {s: len(data[s]["df"]) for s in self.symbols}
        total_len = min(lengths.values())
        folds = self._folds(total_len)
        self.halted = False
        self.halt_cause = None

        for fnum, (ts, te_start, te_end) in enumerate(folds):
            if self.halted:
                break
            if progress:
                progress(f"fold {fnum + 1}/{len(folds)}  train=[{ts},{te_start}) test=[{te_start},{te_end})")
            sub_cap = running_capital / len(self.symbols)
            prepared = {}                       # sym -> (fmat, sig, logret)

            for sym in self.symbols:
                df5 = data[sym]["df"].iloc[ts:te_end]
                macro = data[sym]["macro"]
                # The active Phase 11 strategy does not use HMM regime labels
                # (HMM-derived features were removed from the feature matrix),
                # so no per-fold HMM fitting/prediction is needed here.
                #
                # features on train+test concatenated (causal warm-up), slice test only
                fmat_full = compute_feature_matrix(df5, macro)
                sig_full = generate_signals(fmat_full)

                test_start_ts = df5.index[te_start - ts]
                test_mask = fmat_full.index >= test_start_ts
                fmat = fmat_full[test_mask]
                sig = sig_full[test_mask]
                # drop only rows that still have NaN in trading-critical columns
                # (train window is large enough that EMA200/macro features are warm here)
                core = [c for c in ("f_zscore", "f_rsi_14", "f_bb_mid", "f_atr",
                                    "f_macro_ema50", "f_macro_ema200") if c in fmat.columns]
                valid = fmat[core].notna().all(axis=1)
                fmat = fmat[valid]
                sig = sig.loc[fmat.index]
                logret = pd.Series(np.log(fmat_full["close"]).diff(),
                                   index=fmat_full.index, dtype=float)
                # Phase 16 config-gated entry vetoes (fail-open without funding)
                blocked_funding = set()
                if (self.research_filter.get("enabled")
                        and self.research_filter.get("funding_enabled")):
                    fseries = funding_series.get(sym)
                    if fseries is not None and len(fseries):
                        aligned = fseries.reindex(fmat.index, method="ffill")
                        blocked_funding = funding_blocked_indices(
                            sig["signal"], aligned, self.research_filter)
                        self.filter_blocked[sym] = (
                            self.filter_blocked.get(sym, 0) + len(blocked_funding))
                prepared[sym] = (fmat, sig, logret, blocked_funding)

            # aligned log-return grid for the correlation veto
            logret_df = pd.concat({s: p[2] for s, p in prepared.items()}, axis=1).sort_index()

            # ---- iterative constrained simulation: simulate with the current
            # rejected-bar set, apply portfolio constraints (max concurrent +
            # side-aware correlation veto), add any newly rejected bars, and
            # repeat until no new rejection appears.  Skipping a rejected entry
            # can reveal later signals, so a single constraint pass would leave
            # those newly revealed entries unvetted.
            rejected = {sym: set() for sym in prepared}
            converged = False
            trades_by_sym = {}
            eq_by_sym = {}
            for _pass in range(100):
                trades_by_sym = {}
                eq_by_sym = {}
                for sym, (fmat, sig, _, blocked_funding) in prepared.items():
                    eq = {}
                    trs = []
                    skip = set(blocked_funding) | set(rejected.get(sym, set()))
                    self._simulate_symbol(fmat, sig, sub_cap, sym, eq, trs,
                                          skip_entries=skip)
                    trades_by_sym[sym] = trs
                    eq_by_sym[sym] = eq
                new_rejected = self._apply_portfolio_constraints(
                    trades_by_sym, logret_df)
                added = False
                for sym, idxs in new_rejected.items():
                    cur = rejected.setdefault(sym, set())
                    diff = set(idxs) - cur
                    if diff:
                        cur.update(diff)
                        added = True
                if not added:
                    converged = True
                    break
            if not converged:
                raise RuntimeError("portfolio constraints failed to converge")

            fold_trades = []
            sym_equity = []
            for sym in prepared:
                fold_trades.extend(trades_by_sym.get(sym, []))
                if eq_by_sym.get(sym):
                    sym_equity.append(pd.Series(eq_by_sym[sym]).sort_index())

            if sym_equity:
                sym_equity = [s for s in sym_equity if len(s) > 0]
            if sym_equity:
                # sum per-symbol equity ONLY on bars where every symbol has a value
                # (min_count=N), then forward-fill small gaps. Summing partial
                # symbol sets produced phantom head-of-series drawdowns when
                # per-symbol NaN-drops misaligned the union grid.
                combined = pd.concat(sym_equity, axis=1).sum(axis=1, min_count=len(sym_equity))
                combined = combined.ffill().dropna()
                eq_series = combined.sort_index()
                equity_frames.append(eq_series)
                # carry the realized portfolio value into the next fold (compounding)
                running_capital = float(eq_series.iloc[-1])
                # -15% max drawdown circuit breaker (causal peak-to-trough equity)
                running_peak = eq_series.cummax().clip(lower=peak_equity)
                dd_min = float(((eq_series - running_peak) / running_peak).min())
                peak_equity = max(peak_equity, float(eq_series.iloc[-1]))
                if dd_min <= settings.MAX_DD_HALT_PCT:
                    self.halted = True
                    self.halt_cause = (f"max drawdown halt: dd={dd_min * 100:.2f}% "
                                       f"<= {settings.MAX_DD_HALT_PCT * 100:.0f}% at fold {fnum + 1}")
                    if progress:
                        progress(self.halt_cause)
            results_trades.extend(fold_trades)
            if self.halted:
                break

        all_eq = pd.concat(equity_frames).sort_index() if equity_frames else pd.Series(dtype=float)
        all_eq = all_eq[~all_eq.index.duplicated(keep="last")]
        return BacktestResult(results_trades, all_eq, self.capital,
                              halted=self.halted, halt_cause=self.halt_cause,
                              filter_blocked=dict(self.filter_blocked))


class BacktestResult:
    def __init__(self, trades, equity, initial_capital, halted=False, halt_cause=None,
                 filter_blocked=None):
        self.trades = trades
        self.equity = equity
        self.initial_capital = initial_capital
        self.halted = halted
        self.halt_cause = halt_cause
        self.filter_blocked = filter_blocked or {}

    @property
    def final_equity(self):
        return float(self.equity.iloc[-1]) if len(self.equity) else self.initial_capital

    @property
    def total_return_pct(self):
        return (self.final_equity / self.initial_capital - 1.0) * 100.0

    def metrics(self):
        tr = self.trades
        eq = self.equity
        rets = eq.pct_change().dropna()
        wins = [t for t in tr if t.pnl_usd > 0]
        losses = [t for t in tr if t.pnl_usd <= 0]
        gross_profit = sum(t.pnl_usd for t in wins)
        gross_loss = abs(sum(t.pnl_usd for t in losses))
        pf = gross_profit / gross_loss if gross_loss > 0 else (np.inf if gross_profit > 0 else 0.0)
        r = np.array([t.r_multiple for t in tr]) if tr else np.array([], dtype=float)
        expectancy = r.mean() if len(r) else 0.0
        std_r = r.std(ddof=1) if len(r) > 1 else 1.0
        sqn = (expectancy / std_r) * np.sqrt(len(r)) if std_r > 0 else 0.0
        peak = eq.cummax().clip(lower=self.initial_capital)
        dd = ((eq - peak) / peak).min() if len(eq) else 0.0
        n = len(tr)
        win_rate = (len(wins) / n) if n else 0.0
        return {
            "trades": n,
            "final_equity": round(self.final_equity, 2),
            "total_return_pct": round(self.total_return_pct, 2),
            "max_drawdown_pct": round(dd * 100, 2),
            "profit_factor": round(pf, 3) if np.isfinite(pf) else float("inf"),
            "win_rate_pct": round(win_rate * 100, 2),
            "expectancy_R": round(float(expectancy), 3),
            "std_R": round(float(std_r), 3),
            "SQN": round(float(sqn), 2),
            "avg_hold_candles": round(float(np.mean([t.hold_candles for t in tr])), 1) if n else 0.0,
            "longs": sum(1 for t in tr if t.side == 1),
            "shorts": sum(1 for t in tr if t.side == -1),
        }

    def report(self):
        from rich.console import Console
        from rich.table import Table
        console = Console()
        m = self.metrics()
        console.print("\n[bold cyan]====== MIMIR-9 WALK-FORWARD BACKTEST — RAW RESULTS ======[/]")
        table = Table(title=f"Portfolio ({len(self.trades)} trades)")
        table.add_column("Metric", style="cyan")
        table.add_column("Value", style="green")
        for k, v in m.items():
            table.add_row(str(k), str(v))
        console.print(table)
        if self.trades:
            t = Table(title="Last 20 trades")
            for col in ("Time", "Side", "Entry", "Exit", "P&L%", "Hold", "Reason"):
                t.add_column(col)
            for tr in self.trades[-20:]:
                t.add_row(str(tr.entry_time)[:16], "LONG" if tr.side == 1 else "SHORT",
                          f"{tr.entry_price:.2f}", f"{tr.exit_price:.2f}",
                          f"{tr.pnl_pct:+.2f}", str(tr.hold_candles), tr.exit_reason)
            console.print(t)
        return m