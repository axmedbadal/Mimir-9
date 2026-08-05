"""MIMIR-9: The Council - 7 voting agents + 1 synthesizer. Receives a full MarketState.

Agent votes are in {-1 (SHORT), 0 (WAIT/NO), +1 (LONG)}. Each also returns a confidence.
Agent 8 (SYNTHESIS) does not vote; it weights the 7 votes by each agent's historical
directional accuracy in the CURRENT HMM regime. Weighted consensus must exceed the
threshold to execute.

Every agent returns the exact mathematical reason that produced its vote (the "log"
the spec demands).
"""

import numpy as np

from config import settings


class MarketState:
    """Lightweight container of a single decision bar's causal features + cross-asset ctx."""
    def __init__(self, row_dict, btc_ret_5=0.0, funding=None, consensus_hist=None):
        self.f = row_dict            # dict of feature name -> value
        self.btc_ret_5 = btc_ret_5     # last-5-bar BTC return (cross-asset signal)
        self.funding = funding if funding is not None else np.nan
        self.consensus_hist = consensus_hist or []   # previous council verdicts (for regimes)


class Agent:
    name = "agent"
    def __call__(self, ms, side, regime):      # returns (vote: int/fractional, confidence, reason)
        raise NotImplementedError


class Agent1_Logic(Agent):
    name = "1_LOGIC"
    def __call__(self, ms, side, regime):
        z = ms.f.get("f_zscore", 0.0)
        thresh = settings.Z_HIGHVOL if regime == "HIGH_VOL" else settings.Z_LOWVOL
        p_high = ms.f.get("f_regime_highvol_proba", 0.0)
        # statistical significance: z beyond threshold scaled by regime proba
        # (small inflation 0.15 so HIGH_VOL does not veto at the strategy's own entry threshold)
        eff = thresh * (1.0 + 0.15 * (p_high - 0.5))
        vote = 0
        if side == 1 and z <= -eff:
            vote = 1
        elif side == -1 and z >= eff:
            vote = -1
        conf = min(1.0, abs(z) / eff) if eff > 0 else 0.5
        return vote, conf, f"z={z:.2f} vs eff_thresh={eff:.2f} regime={regime}"


class Agent2_Strategy(Agent):
    name = "2_STRATEGY"
    def __call__(self, ms, side, regime):
        # Expected value from RSI-bounded exhaustion + z-depth used as win-prob proxy
        rsi = ms.f.get("f_rsi_14", 50.0)
        if side == 1:
            win_p = min(0.65, 0.50 + (35.0 - rsi) / 350.0 + abs(ms.f.get("f_zscore", 0)) / 40.0)
            adr = abs(ms.f.get("f_atr_pct", 0.3) or 0.3)
            pot_win = 2.0 * adr
            pot_loss = settings.TIME_STOP * abs(ms.f.get("f_ret", 0) or 0) or adr
        else:
            win_p = min(0.65, 0.50 + (rsi - 65.0) / 350.0 + abs(ms.f.get("f_zscore", 0)) / 40.0)
            adr = abs(ms.f.get("f_atr_pct", 0.3) or 0.3)
            pot_win = 2.0 * adr
            pot_loss = adr
        pot_loss = max(1e-6, pot_loss)
        ev = win_p * pot_win - (1 - win_p) * pot_loss
        vote = 0
        conf = min(1.0, abs(ev) / (pot_win) if pot_win else 0.5)
        if ev <= 0:
            vote = 0
            conf = 0.5
        else:
            vote = side
        return vote, conf, f"win_p={win_p:.2f} win={pot_win:.3f} loss={pot_loss:.3f} EV={ev:.4f}"


class Agent3_FirstPrinciples(Agent):
    name = "3_FIRST_PRINCPLS"
    def __call__(self, ms, side, regime):
        # structural break: 20-period mean shift vs vol.
        # f_mom_21 is a 21-bar cumulative return; normalize by sqrt(21) to a per-bar
        # drift so the check is timeframe-invariant (was calibrated on 5m bars).
        drift = abs(ms.f.get("f_mom_21", 0.0) or 0.0) / np.sqrt(21.0)
        vol = abs(ms.f.get("f_vol_30", 0.0) or 0.0)
        shift_per_5 = drift
        # if the rolling mean is drifting >> vol, MR premise (stationarity) is invalid
        invalid = shift_per_5 > (1.0 * vol + 1e-9)
        vote = 1 if side == 1 else -1
        if invalid:
            vote = 0
        return vote, 1.0 if not invalid else 0.0, \
            f"shift5={shift_per_5:.5f} vs vol={vol:.5f} invalid_mean={invalid}"


class Agent4_Systems(Agent):
    name = "4_SYSTEMS"
    def __call__(self, ms, side, regime):
        # cross-asset: BTC dumping rejects alt LONGS
        if side == 1 and ms.btc_ret_5 < -0.005:
            return 0, 0.8, f"BTC dumping (ret5={ms.btc_ret_5:.4f}) -> reject alt LONG"
        if side == -1 and ms.btc_ret_5 > 0.005:
            return 0, 0.6, f"BTC ripping (ret5={ms.btc_ret_5:.4f}) -> reject alt SHORT"
        return (1 if side == 1 else -1), 0.5, f"no cross-asset conflict (btc_ret5={ms.btc_ret_5:.4f})"


class Agent5_Risk(Agent):
    name = "5_RISK"
    def __call__(self, ms, side, regime):
        # drawdown / correlation containment veto (portfolio-level inputs passed via consensus_hist)
        dd = ms.f.get("_live_drawdown", 0.0) or 0.0
        if dd <= settings.MAX_DRAWDOWN_HALT:
            return 0, 1.0, f"portfolio drawdown {dd:.2f} exceeds halt -> VETO"
        return (1 if side == 1 else -1), 0.5, f"heat ok (dd={dd:.2f})"


class Agent6_Microstructure(Agent):
    name = "6_MICROSTRUCTURE"
    def __call__(self, ms, side, regime):
        # squeeze detection: heavy short delta + negative funding (shorts pay longs)
        delta = ms.f.get("f_vol_delta_20", 0.0) or 0.0
        funding = ms.funding if np.isfinite(ms.funding) else 0.0
        squeeze = (delta < 0) and (funding < 0)
        if squeeze:
            return 0, 0.9, f"SQUEEZE setup: delta={delta:.0f} funding={funding:.2e} -> WAIT"
        return (1 if side == 1 else -1), 0.5, f"no squeeze (delta={delta:.0f}, funding={funding:.2e})"


class Agent7_ML(Agent):
    """Oracle votes on TRADE WIN PROBABILITY (Phase 7): p = P(trade in `side` wins).
    Approves the side when p is well above base rate, vetoes when p is well below,
    abstains in the ambiguous band. This is the actual-strategy filter."""
    name = "7_ML_ORACLE"
    def __init__(self, predictor, approve=0.60, veto=0.45):
        self.predictor = predictor
        self.approve = approve
        self.veto = veto
    def __call__(self, ms, side, regime):
        p = self.predictor(ms)          # P(trade in `side` direction wins)
        self.last_p = p
        vote = 0
        if p >= self.approve:
            vote = side
        elif p <= self.veto:
            vote = -side                # probable loser -> vote against
        conf = min(1.0, abs(p - 0.5) * 3.0)
        return vote, conf, f"ML P(win)={p:.3f}"


class Agent1_Liquidation(Agent):
    """Phase 8 (derivatives): does the volume profile confirm a liquidation event
    (wipe-out) or just normal selling? For LONG setups we require a heavy-volume
    capitulation candle with a large body; for SHORT setups a volume-confirmed pump."""
    name = "1_LIQUIDATION"
    def __call__(self, ms, side, regime):
        vol_ratio = ms.f.get("f_vol_ratio_20", 1.0) or 0.0
        cascade = ms.f.get("f_cascade", 0.0) or 0.0
        pump = ms.f.get("f_pump", 0.0) or 0.0
        if side == 1:
            confirmed = (vol_ratio >= 2.0) and cascade >= 0.5
            conf = min(1.0, 0.5 + 0.25 * (vol_ratio - 1.0))
            reason = f"cap vol_ratio={vol_ratio:.1f}x cascade={cascade:.0f} confirmed={confirmed}"
        else:
            confirmed = (vol_ratio >= 1.3) and (pump >= 0.5 or (ms.f.get("f_rsi_14", 0) or 0) >= 78)
            conf = min(1.0, 0.5 + 0.2 * (vol_ratio - 1.0))
            reason = f"pump vol_ratio={vol_ratio:.1f}x pump={pump:.0f} rsi={ms.f.get('f_rsi_14', 0):.1f} confirmed={confirmed}"
        return (1 if side == 1 else -1) if confirmed else 0, conf, reason


class Agent6_FundingVeto(Agent):
    """Phase 8 (derivatives): vetoes if funding is NOT actually extreme for the setup.
    LONG (squeeze reversal) needs funding very negative (longs wiped / cascade).
    SHORT (overleveraged longs) needs funding very positive."""
    name = "6_FUNDING"
    def __call__(self, ms, side, regime):
        neg_ext = (ms.f.get("f_funding_neg_extreme", 0.0) or 0.0) >= 0.5
        pos_ext = (ms.f.get("f_funding_pos_extreme", 0.0) or 0.0) >= 0.5
        oi_drop = (ms.f.get("f_oi_change", 0.0) or 0.0) <= -0.05
        if side == 1:
            extreme = neg_ext or oi_drop
            conf = 0.9 if extreme else 0.7
            reason = f"funding={ms.f.get('f_funding', float('nan')):.5f} neg_extreme={neg_ext} oi_drop={oi_drop}"
        else:
            extreme = pos_ext
            conf = 0.9 if extreme else 0.7
            reason = f"funding={ms.f.get('f_funding', float('nan')):.5f} pos_extreme={pos_ext}"
        return (1 if side == 1 else -1) if extreme else 0, conf, reason


class Agent7_TrendVeto(Agent):
    """Phase 8: pure trend-following veto. If the 1D macro trend (EMA50>EMA200 on the
    1D frame) is strongly against the setup, veto. Trend-aligned setups pass."""
    name = "7_TREND"
    def __call__(self, ms, side, regime):
        macro = ms.f.get("f_macro_trend", 0.5)
        if macro is None or np.isnan(macro):
            return (1 if side == 1 else -1), 0.3, "no macro trend data"
        up = macro > 0.5
        if side == 1 and not up:
            return 0, 0.9, f"1D trend DOWN (macro={macro:.0f}) -> veto LONG"
        if side == -1 and up:
            return 0, 0.9, f"1D trend UP (macro={macro:.0f}) -> veto SHORT"
        return (1 if side == 1 else -1), 0.5, f"1D trend aligned (macro={macro:.0f})"


class Agent1_VolatilityExpansion(Agent):
    """Phase 9: veto a breakout when ATR is contracting (low-vol squeeze fakeout).
    f_atr_expand = current ATR% / 20-bar average ATR%. < 0.85 = shrinking."""
    name = "1_VOL_EXP"
    def __call__(self, ms, side, regime):
        expand = ms.f.get("f_atr_expand", 1.0) or 1.0
        if expand < 0.85:
            return 0, 0.9, f"ATR shrinking (expand={expand:.2f}) -> fakeout, VETO"
        return (1 if side == 1 else -1), 0.5, f"ATR expanding (expand={expand:.2f})"


class Agent2_TrendAlign(Agent):
    """Phase 9: veto if the 1D trend (EMA50>EMA200 on the 1D frame) is not aligned
    with the breakout direction."""
    name = "2_TREND_ALIGN"
    def __call__(self, ms, side, regime):
        macro = ms.f.get("f_macro_trend", 0.5)
        if macro is None or np.isnan(macro):
            return (1 if side == 1 else -1), 0.3, "no macro trend data"
        up = macro > 0.5
        if side == 1 and not up:
            return 0, 0.9, f"1D trend DOWN (macro={macro:.0f}) -> VETO long breakout"
        if side == -1 and up:
            return 0, 0.9, f"1D trend UP (macro={macro:.0f}) -> VETO short breakout"
        return (1 if side == 1 else -1), 0.5, f"1D trend aligned (macro={macro:.0f})"


class Agent4_CorrelatedBreakout(Agent):
    """Phase 9: confidence scales with correlated assets (ETH/SOL) breaking out in
    the same direction (f_cross_dir in [-1,1], mean sign of others' 3-bar returns)."""
    name = "4_CORR_BO"
    def __call__(self, ms, side, regime):
        cd = ms.f.get("f_cross_dir", 0.0) or 0.0
        if side == 1:
            aligned = cd > 0.3
            conf = min(1.0, 0.4 + 0.5 * abs(cd))
        else:
            aligned = cd < -0.3
            conf = min(1.0, 0.4 + 0.5 * abs(cd))
        return (1 if side == 1 else -1), conf, f"cross_dir={cd:+.2f} {'correlated' if aligned else 'isolated'}"


class Agent1_LeadValidation(Agent):
    """Phase 10: veto when the BTC impulse is not backed by real volume (fakeout).
    f_leader_vol_ratio = BTC 5M volume / 20-period avg volume at the impulse bar."""
    name = "1_LEAD_VOL"
    def __call__(self, ms, side, regime):
        vr = ms.f.get("f_leader_vol_ratio", 1.0) or 1.0
        if vr < settings.VOL_SURGE_MULT:
            return 0, 0.9, f"BTC impulse volume weak (lead vol_ratio={vr:.2f}) -> VETO"
        return (1 if side == 1 else -1), 0.5, f"BTC impulse volume real (lead vol_ratio={vr:.2f})"


class Agent2_LagDetection(Agent):
    """Phase 10: veto when the follower has ALREADY broken its own 10-candle range
    (the lag is gone - entering now pays the chase, not the lag)."""
    name = "2_LAG"
    def __call__(self, ms, side, regime):
        inside = ms.f.get("f_follower_inside", 0.0) or 0.0
        if inside < 0.5:
            return 0, 0.9, f"follower already broke range (inside={inside:.0f}) -> lag gone, VETO"
        return (1 if side == 1 else -1), 0.5, f"follower still inside range (lag intact, inside={inside:.0f})"


class Agent3_Liquidity(Agent):
    """Phase 10: veto when the follower's 5M volume is < 80% of its 20-period
    average (illiquid move -> unreliable fill / spread blowout)."""
    name = "3_LIQUIDITY"
    def __call__(self, ms, side, regime):
        vr = ms.f.get("f_vol_ratio_20", 1.0) or 1.0
        if vr < settings.LIQ_VETO_FRAC:
            return 0, 0.9, f"follower volume thin (vol_ratio={vr:.2f}) -> VETO"
        return (1 if side == 1 else -1), 0.5, f"follower liquid (vol_ratio={vr:.2f})"


class Agent4_SpreadRisk(Agent):
    """Phase 10: veto when ATR has collapsed below 80% of its 20-period average
    (spread/friction dominates a too-tight range)."""
    name = "4_SPREAD"
    def __call__(self, ms, side, regime):
        ar = ms.f.get("f_atr_ratio_20", 1.0) or 1.0
        if ar < settings.ATR_SPREAD_VETO:
            return 0, 0.9, f"ATR collapsed (ratio={ar:.2f}) -> spread risk, VETO"
        return (1 if side == 1 else -1), 0.5, f"ATR healthy (ratio={ar:.2f})"


class Agent1_RegimeCheck(Agent):
    """Phase 11: veto unless the DAILY trend is strong enough - price must sit more
    than 1 Daily ATR away from the Daily EMA20 (f_daily_dist_atr), so we never chase
    a flat/whipsaw daily regime."""
    name = "1_REGIME"
    def __call__(self, ms, side, regime):
        dist = ms.f.get("f_daily_dist_atr", 0.0) or 0.0
        if np.isnan(dist):
            return (1 if side == 1 else -1), 0.3, "no daily dist data"
        if side == 1 and dist < settings.EXEC_REGIME_STRONG_ATR:
            return 0, 0.9, f"daily trend too weak for long (dist={dist:.2f} ATR) -> VETO"
        if side == -1 and dist > -settings.EXEC_REGIME_STRONG_ATR:
            return 0, 0.9, f"daily trend too weak for short (dist={dist:.2f} ATR) -> VETO"
        return (1 if side == 1 else -1), 0.5, f"daily trend strong (dist={dist:.2f} ATR)"


class Agent2_PullbackQuality(Agent):
    """Phase 11: veto unless the 5M RSI actually CROSSED the 35/65 trigger within the
    last 3 candles (a real pullback that bounced), not just hovering below/above."""
    name = "2_PULLBACK"
    def __call__(self, ms, side, regime):
        if side == 1:
            crossed = bool(ms.f.get("f_rsi_cross_low", 0.0) or 0.0)
            if not crossed:
                return 0, 0.9, "RSI did not cross 35 in last 3 bars -> VETO"
            return 1, 0.5, "RSI crossed 35 (pullback bounce)"
        else:
            crossed = bool(ms.f.get("f_rsi_cross_high", 0.0) or 0.0)
            if not crossed:
                return 0, 0.9, "RSI did not cross 65 in last 3 bars -> VETO"
            return -1, 0.5, "RSI crossed 65 (pullback bounce)"


class Agent3_DailyVolatility(Agent):
    """Phase 11: veto when the DAILY ATR is shrinking (f_macro_atr_ratio = current
    Daily ATR / 20-day average Daily ATR), i.e. the daily trend is drying up."""
    name = "3_DAILY_VOL"
    def __call__(self, ms, side, regime):
        ratio = ms.f.get("f_macro_atr_ratio", 1.0) or 1.0
        if np.isnan(ratio):
            return (1 if side == 1 else -1), 0.3, "no daily ATR data"
        if ratio < settings.EXEC_ATR_EXPAND_MIN:
            return 0, 0.9, f"daily ATR shrinking (ratio={ratio:.2f}) -> VETO"
        return (1 if side == 1 else -1), 0.5, f"daily ATR expanding (ratio={ratio:.2f})"


def impulse_council(threshold=0.75):
    """Phase 10 Council: strict impulse gate (consensus 0.75):
    1_LEAD_VOL - BTC impulse must have real volume
    2_LAG      - follower must still be inside its own range (lag intact)
    3_LIQUIDITY- follower volume >= 80% of 20-period average
    4_SPREAD   - ATR >= 80% of 20-period average (no collapsed spread)"""
    return Council(agents=[
        Agent1_LeadValidation(), Agent2_LagDetection(),
        Agent3_Liquidity(), Agent4_SpreadRisk(),
    ], threshold=threshold)


def derivatives_council(threshold=settings.CONSENSUS_THRESHOLD):
    """Phase 8 Council: derivatives-aware agents 1/6 + trend veto 7, keeping the
    strategy/systems/risk agents from the shared infrastructure."""
    return Council(agents=[
        Agent1_Liquidation(), Agent2_Strategy(), Agent3_FirstPrinciples(),
        Agent4_Systems(), Agent5_Risk(), Agent6_FundingVeto(), Agent7_TrendVeto(),
    ], threshold=threshold)


def breakout_council(threshold=settings.CONSENSUS_THRESHOLD):
    """Phase 9 Council: filters OUT bad breakouts (ATR squeeze, trend misalignment,
    isolated moves) while trend-aligned correlated breakouts pass."""
    return Council(agents=[
        Agent1_VolatilityExpansion(), Agent2_TrendAlign(),
        Agent4_CorrelatedBreakout(), Agent7_TrendVeto(),
    ], threshold=threshold)


def execution_council(threshold=settings.EXEC_CONSENSUS):
    """Phase 11 Council (Institutional Execution Model): 3 veto-style agents gating
    the 5M pullback trigger on the DAILY alpha chart.
    1_REGIME      - daily trend must be >= 1 ATR strong (else it's a flat market)
    2_PULLBACK    - 5M RSI must have really crossed 35/65 in the last 3 bars
    3_DAILY_VOL   - daily ATR must be expanding, not drying up"""
    return Council(agents=[
        Agent1_RegimeCheck(), Agent2_PullbackQuality(), Agent3_DailyVolatility(),
    ], threshold=threshold)


class Council:
    """Runs agents on a MarketState. Uses an AccuracyRegistry to weight votes by
    per-agent, per-regime historical accuracy (Agent 8 synthesis)."""

    def __init__(self, ml_agent=None, threshold=settings.CONSENSUS_THRESHOLD,
                 agents=None):
        if agents is None:
            agents = [
                Agent1_Logic(), Agent2_Strategy(), Agent3_FirstPrinciples(),
                Agent4_Systems(), Agent5_Risk(), Agent6_Microstructure(),
            ]
            if ml_agent is not None:
                agents.append(ml_agent)
        self.agents = agents
        self.threshold = threshold
        self.acc = {}   # {(agent_name, regime): [0/1, ...]}

    # ---- accuracy registry ----
    def record(self, agent_name, regime, correct):
        key = (agent_name, regime)
        self.acc.setdefault(key, []).append(1.0 if correct else 0.0)
        if len(self.acc[key]) > 300:
            self.acc[key] = self.acc[key][-300:]

    def _weight(self, agent_name, regime):
        key = (agent_name, regime)
        hist = self.acc.get(key, [])
        return max(0.4, float(np.mean(hist))) if hist else 0.5

    # ---- decision ----
    def decide(self, ms, side, regime):
        votes = []          # (agent, vote, confidence, reason, weight)
        wsum_agree_1 = 0.0
        wsum_agree_neg = 0.0
        wtotal = 0.0
        details = []
        for agent in self.agents:
            vote, conf, reason = agent(ms, side, regime)
            w = self._weight(agent.name, regime) * (0.5 + 0.5 * conf)
            votes.append((agent.name, vote, conf, reason, w))
            details.append({"agent": agent.name, "vote": vote, "conf": round(conf, 3),
                            "weight": round(w, 3), "reason": reason})
            wtotal += w
            if vote == 1:
                wsum_agree_1 += w
            elif vote == -1:
                wsum_agree_neg += w
        if wtotal == 0:
            return {"verdict": 0, "score": 0.0, "votes": details, "ml_prob": None}

        # weighted majority vote
        if wsum_agree_1 >= wsum_agree_neg:
            final, wv = 1, wsum_agree_1
        else:
            final, wv = -1, wsum_agree_neg
        score = wv / wtotal
        # ML probability for the record (if Oracle present)
        ml_prob = None
        ml_p = None
        for d in details:
            if d["agent"] == "7_ML_ORACLE":
                ml_prob = d["conf"]
        for agent in self.agents:
            if agent.name == "7_ML_ORACLE":
                ml_p = getattr(agent, "last_p", None)
        if score < self.threshold:
            verdict = 0
        else:
            verdict = final
        return {"verdict": verdict, "score": round(score, 3),
                "votes": details, "ml_prob": ml_prob, "ml_p": ml_p}