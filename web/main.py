"""MIMIR-9 Phase 13.3: Web Dashboard (FastAPI + WebSocket, public Binance data).

Serves the Bloomberg-style web dashboard and pushes live market state to all
connected browsers over /ws every 5 seconds. No API keys required - all data
comes from Binance PUBLIC klines endpoints.

Self-hosted charting: /api/klines/{symbol} feeds OHLCV candles + EMA(20) to the
browser, which draws them with the local lightweight-charts library. Zero
external chart services.

Run:  uvicorn web.main:app --host 0.0.0.0 --port 8000 --reload
"""

import asyncio
import json
import math
import time
from contextlib import asynccontextmanager, suppress
from pathlib import Path

from fastapi import FastAPI, HTTPException, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from config import settings
from web.core.engine import MarketEngine, ema, fetch_klines, rsi, BINANCE_SYMBOLS
from web.core.tracker import PaperTracker
from intelligence.market_intelligence import build_market_intelligence
from intelligence.research_context import LiquidationTracker, ResearchContextCache
from risk.research_filters import evaluate_entry_filters

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

engine = MarketEngine()
tracker = PaperTracker()
_RESEARCH_CACHE = ResearchContextCache(
    ttl=getattr(settings, "RESEARCH_CONTEXT_REFRESH_SECONDS", 300),
    timeout=getattr(settings, "RESEARCH_CONTEXT_TIMEOUT_SECONDS", 8.0),
)
_LIQUIDATIONS = LiquidationTracker(
    window_seconds=getattr(settings, "LIQUIDATION_WINDOW_SECONDS", 3600))


def _research_context_snapshot():
    """Merge cached public context with the live rolling liquidation stream."""
    base = _RESEARCH_CACHE.snapshot()
    merged = {pair: dict(fields) for pair, fields in base.items()
              if isinstance(fields, dict)}
    for pair, fields in _LIQUIDATIONS.snapshot(
            list(engine.symbols), include_empty=True).items():
        merged.setdefault(pair, {})["liquidations"] = fields
    return merged

# latest full state broadcast to clients
LATEST = {"state": {}, "positions": {}, "metrics": {}, "signals": [], "ts": 0}
TRADE_SIGNALS = []          # rolling signal log (newest last)
_LAST_INTELLIGENCE = None   # read-only snapshot cache for diffing "what changed"
_FILTER_LOG = {}            # throttle repeated Phase 16 veto log lines


def _intelligence_snapshot():
    snapshot = LATEST.get("intelligence")
    if snapshot:
        return snapshot
    return build_market_intelligence(
        dict(engine.state),
        metrics=LATEST.get("metrics") or {},
        derivatives=_research_context_snapshot(),
    )


class ConnectionManager:
    def __init__(self):
        self.active: list[WebSocket] = []

    async def connect(self, ws: WebSocket):
        await ws.accept()
        self.active.append(ws)

    def disconnect(self, ws: WebSocket):
        if ws in self.active:
            self.active.remove(ws)

    async def broadcast(self, payload: dict):
        if not self.active:
            return
        data = json.dumps(payload, default=str)
        sockets = list(self.active)
        results = await asyncio.gather(
            *(ws.send_text(data) for ws in sockets), return_exceptions=True)
        for ws, res in zip(sockets, results):
            if isinstance(res, Exception):
                self.disconnect(ws)


manager = ConnectionManager()


async def _run_tick():
    """One 5s cycle: refresh market state, run paper logic, broadcast.

    All blocking network / SQLite work runs in worker threads so the FastAPI
    event loop stays responsive for HTTP and WebSocket clients.
    """
    global LATEST, TRADE_SIGNALS, _LAST_INTELLIGENCE

    await asyncio.to_thread(engine.refresh)
    state = dict(engine.state)

    def _paper_cycle():
        opened = []
        blocked = []
        filter_ctx = (_research_context_snapshot()
                      if getattr(settings, "PHASE16_ENABLED", False) else {})
        # paper trading: open on fresh CLOSED-bar signals, manage tick stops/targets
        fresh_now = time.time()
        for sym, st in state.items():
            if sym in tracker.positions:
                continue
            side = st.get("signal")
            if side not in (1, -1):
                continue
            px = st.get("current_price")
            bar_open_time = st.get("bar_open_time")
            if (px is None or bar_open_time is None or st.get("stale")
                    or st.get("daily_stale")
                    or engine.is_market_data_stale(sym, now=fresh_now)):
                continue
            try:
                daily_atr = float(st.get("daily_atr14"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(daily_atr) or daily_atr <= 0:
                continue
            if not tracker.claim_entry_bar(sym, side, bar_open_time):
                continue
            # Phase 16 entry vetoes (no-op when PHASE16_ENABLED is False)
            allowed, reason = evaluate_entry_filters(
                sym, side, filter_ctx.get(sym, {}))
            if not allowed:
                blocked.append((sym, side, reason))
                continue
            sl_mult = st.get("sl_atr_mult")
            pos = tracker.open_position(sym, side, px, daily_atr,
                                        sl_mult=sl_mult,
                                        bar_open_time=bar_open_time)
            if pos:
                opened.append((sym, st, pos))
        closures, partials = tracker.manage(state)
        metrics = tracker.metrics(state)
        active = tracker.active_positions(state)
        return opened, closures, partials, metrics, active, blocked

    opened, closures, partials, metrics, active, blocked = await asyncio.to_thread(_paper_cycle)

    for sym, st, pos in opened:
        stamp = time.strftime("%H:%M:%S")
        log = (f"[{stamp}] {sym} {'LONG' if st['signal'] == 1 else 'SHORT'} @ ${pos['entry']:.4f} "
               f"| Daily ATR SL: ${pos['sl']:.4f}")
        TRADE_SIGNALS.append(log)
        TRADE_SIGNALS = TRADE_SIGNALS[-50:]

    filter_now = time.time()
    for sym, side, reason in blocked:
        key = (sym, side, reason)
        if filter_now - _FILTER_LOG.get(key, 0.0) < 300.0:
            continue
        _FILTER_LOG[key] = filter_now
        if len(_FILTER_LOG) > 200:
            for stale in [k for k, ts in _FILTER_LOG.items()
                          if filter_now - ts >= 300.0]:
                _FILTER_LOG.pop(stale, None)
        stamp = time.strftime("%H:%M:%S")
        tag = "LONG" if side == 1 else "SHORT"
        TRADE_SIGNALS.append(
            f"[{stamp}] {sym} {tag} entry BLOCKED (Phase 16): {reason}")
        TRADE_SIGNALS = TRADE_SIGNALS[-50:]

    for sym, side, reason, pnl, exit_px in closures:
        stamp = time.strftime("%H:%M:%S")
        tag = "LONG" if side == 1 else "SHORT"
        TRADE_SIGNALS.append(f"[{stamp}] {sym} {tag} CLOSED @ ${exit_px:.4f} | P&L: {pnl:+.2f} USDT ({reason})")
        TRADE_SIGNALS = TRADE_SIGNALS[-50:]
    for sym, side, pnl, exit_px in partials:
        stamp = time.strftime("%H:%M:%S")
        tag = "LONG" if side == 1 else "SHORT"
        TRADE_SIGNALS.append(f"[{stamp}] {sym} {tag}: 50% closed at ${exit_px:.4f} ({pnl:+.2f} USDT). SL moved to Breakeven.")
        TRADE_SIGNALS = TRADE_SIGNALS[-50:]

    # Phase 15 read-only intelligence snapshot (no orders / no strategy changes)
    intelligence = build_market_intelligence(
        state, metrics=metrics, positions=active,
        derivatives=_research_context_snapshot(), previous=_LAST_INTELLIGENCE)
    _LAST_INTELLIGENCE = intelligence

    LATEST = {
        "state": state,
        "positions": tracker.positions,
        "active_positions": active,
        "metrics": metrics,
        "intelligence": intelligence,
        "session_metrics": {
            "total_equity": metrics["equity"],
            "open_pnl": metrics["open_pnl"],
            "realized_pnl": metrics["realized"],
            "trade_count": metrics["trades_taken"],
            "win_rate": metrics["win_rate_pct"],
        },
        "signals": TRADE_SIGNALS,
        "ts": time.time(),
        "halted": tracker.halted,
        "halt_reason": metrics.get("halt_reason"),
    }
    await manager.broadcast(LATEST)


async def background_loop():
    """Run every 5 seconds. The first tick is guarded too so a startup outage
    cannot silently kill the background task."""
    while True:
        try:
            await _run_tick()
        except Exception as e:
            print(f"[main] tick error: {type(e).__name__} {str(e)[:150]}")
        await asyncio.sleep(5)


async def research_context_loop():
    """Best-effort refresh of read-only Phase 15 public research context.

    Runs independently of the trading tick so slow/failed public endpoints can
    never delay or alter market state, paper trading, or orders.
    """
    refresh_seconds = max(
        30.0, float(getattr(settings, "RESEARCH_CONTEXT_REFRESH_SECONDS", 300)))
    while True:
        try:
            await asyncio.to_thread(_RESEARCH_CACHE.refresh, list(engine.symbols))
        except Exception as e:
            print(f"[main] research context error: {type(e).__name__} {str(e)[:150]}")
        await asyncio.sleep(refresh_seconds)


async def liquidation_stream_loop():
    """Consume Binance's public forced-order stream (read-only, no orders)."""
    try:
        import websockets
    except Exception as e:
        print(f"[main] liquidation stream unavailable: {type(e).__name__} {str(e)[:150]}")
        return

    url = getattr(settings, "LIQUIDATION_STREAM_URL",
                  "wss://fstream.binance.com/ws/!forceOrder@arr")
    base_delay = max(1.0, float(getattr(settings, "LIQUIDATION_RECONNECT_SECONDS", 5)))
    delay = base_delay
    while True:
        try:
            async with websockets.connect(
                    url, ping_interval=20, ping_timeout=20, close_timeout=5,
                    max_queue=1024) as ws:
                delay = base_delay
                _LIQUIDATIONS.set_connected(True)
                try:
                    async for message in ws:
                        try:
                            payload = json.loads(message)
                        except Exception:
                            continue
                        _LIQUIDATIONS.ingest(payload)
                finally:
                    _LIQUIDATIONS.set_connected(False)
        except asyncio.CancelledError:
            raise
        except Exception as e:
            print(f"[main] liquidation stream error: {type(e).__name__} {str(e)[:150]}")
            await asyncio.sleep(delay)
            delay = min(delay * 2, 60.0)


@asynccontextmanager
async def lifespan(app: FastAPI):
    tasks = [
        asyncio.create_task(background_loop()),
        asyncio.create_task(research_context_loop()),
        asyncio.create_task(liquidation_stream_loop()),
    ]
    try:
        yield
    finally:
        for task in tasks:
            task.cancel()
        for task in tasks:
            with suppress(asyncio.CancelledError):
                await task


app = FastAPI(title="MIMIR-9 Web Dashboard", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(TEMPLATES_DIR / "index.html")


@app.get("/api/state")
async def api_state():
    return LATEST


@app.get("/api/intelligence")
async def api_intelligence():
    """Read-only Phase 15 market intelligence snapshot (no side effects)."""
    return _intelligence_snapshot()


@app.get("/api/intelligence/{symbol}")
async def api_intelligence_symbol(symbol: str):
    """Read-only Phase 15 intelligence card for one symbol."""
    snapshot = _intelligence_snapshot()
    raw = symbol.upper()
    symbols = snapshot.get("symbols", {})
    pair = None
    if raw in symbols:
        pair = raw
    else:
        for p, bsym in BINANCE_SYMBOLS.items():
            if bsym == raw:
                pair = p
                break
    if pair is None:
        raise HTTPException(status_code=404, detail=f"unknown symbol: {symbol}")
    return {
        "schema_version": snapshot["schema_version"],
        "mode": snapshot["mode"],
        "as_of": snapshot["as_of"],
        "read_only": True,
        "informational_only": True,
        "disclaimer": snapshot["disclaimer"],
        "symbol": symbols[pair],
    }


@app.post("/api/partial/{symbol}")
async def api_partial(symbol: str):
    """Manually bank 50% of an open position at the current live price.

    Mirrors the auto first-target logic: profit realised, remaining leg's
    SL moved to breakeven, signal logged, DB updated.
    """
    global TRADE_SIGNALS
    sym = symbol.upper()
    pos = tracker.positions.get(sym)
    if not pos:
        return {"ok": False, "error": "no open position for " + sym}
    if pos.get("status") != "open":
        return {"ok": False, "error": f"{sym} already partial or closed"}
    if engine.is_market_data_stale(sym):
        return {"ok": False, "error": f"stale market data for {sym}"}
    st = engine.state.get(sym)
    px = st.get("current_price") if st else None
    if px is None:
        return {"ok": False, "error": f"no live price for {sym}"}
    pnl = tracker._partial_close(sym, px, pos)
    tag = "LONG" if pos["side"] == 1 else "SHORT"
    stamp = time.strftime("%H:%M:%S")
    TRADE_SIGNALS.append(
        f"[{stamp}] {sym} {tag}: MANUAL 50% closed at ${px:.4f} ({pnl:+.2f} USDT). SL moved to Breakeven.")
    TRADE_SIGNALS = TRADE_SIGNALS[-50:]
    return {"ok": True, "pair": sym, "pnl": round(pnl, 2), "exit_px": px}


@app.post("/api/close/{symbol}")
async def api_close(symbol: str):
    """Manually close the ENTIRE remaining position at the current live price.

    Realises the full P&L (banked partial + remaining leg), logs it, updates
    the DB. Use this to cut a losing trade or grab profit before TP/SL.
    """
    global TRADE_SIGNALS
    sym = symbol.upper()
    pos = tracker.positions.get(sym)
    if not pos:
        return {"ok": False, "error": "no open position for " + sym}
    if engine.is_market_data_stale(sym):
        return {"ok": False, "error": f"stale market data for {sym}"}
    st = engine.state.get(sym)
    px = st.get("current_price") if st else None
    if px is None:
        return {"ok": False, "error": f"no live price for {sym}"}
    tag = "LONG" if pos["side"] == 1 else "SHORT"
    pnl = tracker._close(sym, px, "MANUAL CLOSE")
    stamp = time.strftime("%H:%M:%S")
    TRADE_SIGNALS.append(
        f"[{stamp}] {sym} {tag} CLOSED @ ${px:.4f} | P&L: {pnl:+.2f} USDT (MANUAL)")
    TRADE_SIGNALS = TRADE_SIGNALS[-50:]
    return {"ok": True, "pair": sym, "pnl": round(pnl, 2), "exit_px": px}


@app.get("/api/klines/{symbol}")
async def api_klines(symbol: str):
    """Return 5M candles + full indicator stack for the self-hosted chart.

    Symbol may be "SOL" or "SOLUSDT". Every indicator is an array of
    {"time": sec, "value": v} aligned to the candles:
      candles, ema, volume, bb_upper, bb_lower, rsi, zscore
    zscore = (close - BB mid) / BB std (20, 2) - the BB-normalised distance.
    """
    raw = symbol.upper()
    if raw in BINANCE_SYMBOLS:
        bsym = BINANCE_SYMBOLS[raw]           # e.g. "SOL" -> "SOLUSDT"
    elif raw in BINANCE_SYMBOLS.values():
        bsym = raw                            # e.g. "SOLUSDT"
    else:
        raise HTTPException(status_code=404, detail=f"unknown symbol: {symbol}")
    try:
        df = await asyncio.to_thread(fetch_klines, bsym, "5m", 300)
    except Exception as e:
        raise HTTPException(status_code=502,
                            detail=f"market data unavailable: {type(e).__name__}")

    def to_series(series):
        rows = []
        for t, v in zip(df["ts"], series):
            if v is None or v != v:      # skip NaN / None (warmup bars)
                continue
            rows.append({"time": int(t) // 1000, "value": float(v)})
        return rows

    candles = [
        {
            "time": int(row["ts"]) // 1000,
            "open": float(row["open"]),
            "high": float(row["high"]),
            "low": float(row["low"]),
            "close": float(row["close"]),
        }
        for _, row in df.iterrows()
    ]

    # EMA(20)
    ema20 = ema(df["close"], 20)
    # Bollinger Bands (20, 2): mid = SMA20, std = population std
    mid = df["close"].rolling(20).mean()
    sd = df["close"].rolling(20).std(ddof=0)
    bb_upper = mid + 2.0 * sd
    bb_lower = mid - 2.0 * sd
    # RSI(14)
    rsi14 = rsi(df["close"], 14)
    # Z-score of price relative to BB mid
    zscore = (df["close"] - mid) / sd.replace(0.0, float("nan"))

    return {
        "symbol": bsym,
        "candles": candles,
        "ema": to_series(ema20),
        "volume": to_series(df["volume"]),
        "bb_upper": to_series(bb_upper),
        "bb_lower": to_series(bb_lower),
        "rsi": to_series(rsi14),
        "zscore": to_series(zscore),
    }


@app.websocket("/ws")
async def websocket_endpoint(ws: WebSocket):
    await manager.connect(ws)
    try:
        await ws.send_text(json.dumps(LATEST, default=str))
        while True:
            await ws.receive_text()   # keep alive / ignore client pings
    except WebSocketDisconnect:
        manager.disconnect(ws)
    except Exception:
        manager.disconnect(ws)
