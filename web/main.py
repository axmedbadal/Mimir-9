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
import time
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from web.core.engine import MarketEngine, ema, fetch_klines, rsi
from web.core.tracker import PaperTracker

BASE_DIR = Path(__file__).resolve().parent
TEMPLATES_DIR = BASE_DIR / "templates"
STATIC_DIR = BASE_DIR / "static"

engine = MarketEngine()
tracker = PaperTracker()

# latest full state broadcast to clients
LATEST = {"state": {}, "positions": {}, "metrics": {}, "signals": [], "ts": 0}
TRADE_SIGNALS = []          # rolling signal log (newest last)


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
        dead = []
        data = json.dumps(payload, default=str)
        for ws in self.active:
            try:
                await ws.send_text(data)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self.disconnect(ws)


manager = ConnectionManager()


async def _run_tick():
    """One 5s cycle: refresh market state, run paper logic, broadcast."""
    global LATEST, TRADE_SIGNALS

    engine.refresh()
    state = engine.state

    # paper trading: open on fresh signals, manage SL / regime-flip exits
    for sym, st in state.items():
        if sym in tracker.positions:
            continue
        if st.get("signal") != 0 and st.get("close") is not None:
            sl_mult = st.get("sl_atr_mult")
            pos = tracker.open_position(sym, st["signal"], st["close"],
                                        st["daily_atr14"] or st["close"] * 0.03,
                                        sl_mult=sl_mult)
            if pos:
                stamp = time.strftime("%H:%M:%S")
                log = (f"[{stamp}] {sym} {'LONG' if st['signal'] == 1 else 'SHORT'} @ ${st['close']:.4f} "
                       f"| Daily ATR SL: ${pos['sl']:.4f}")
                TRADE_SIGNALS.append(log)
                TRADE_SIGNALS = TRADE_SIGNALS[-50:]

    closures, partials = tracker.manage(state)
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

    metrics = tracker.metrics(state)
    LATEST = {
        "state": state,
        "positions": tracker.positions,
        "active_positions": tracker.active_positions(state),
        "metrics": metrics,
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
    """Run every 5 seconds."""
    await _run_tick()
    while True:
        await asyncio.sleep(5)
        try:
            await _run_tick()
        except Exception as e:
            print(f"[main] tick error: {type(e).__name__} {str(e)[:150]}")


@asynccontextmanager
async def lifespan(app: FastAPI):
    task = asyncio.create_task(background_loop())
    yield
    task.cancel()


app = FastAPI(title="MIMIR-9 Web Dashboard", lifespan=lifespan)
app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@app.get("/")
async def index():
    return FileResponse(TEMPLATES_DIR / "index.html")


@app.get("/api/state")
async def api_state():
    return LATEST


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
    st = engine.state.get(sym)
    if not st or st.get("close") is None:
        return {"ok": False, "error": f"no live price for {sym}"}
    px = st["close"]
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
    st = engine.state.get(sym)
    if not st or st.get("close") is None:
        return {"ok": False, "error": f"no live price for {sym}"}
    px = st["close"]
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
    bsym = symbol.upper()
    if not bsym.endswith("USDT"):
        bsym = f"{bsym}USDT"
    df = fetch_klines(bsym, "5m", 300)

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
