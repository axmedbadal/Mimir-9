"""MIMIR-9 Phase 13: Web Dashboard (FastAPI + WebSocket, public Binance data).

Serves the Bloomberg-style web dashboard and pushes live market state to all
connected browsers over /ws every 5 seconds. No API keys required - all data
comes from Binance PUBLIC klines endpoints.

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

from web.core.engine import MarketEngine, TV_SYMBOLS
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
            pos = tracker.open_position(sym, st["signal"], st["close"], st["daily_atr14"] or st["close"] * 0.03)
            if pos:
                stamp = time.strftime("%H:%M:%S")
                log = (f"[{stamp}] {sym} {'LONG' if st['signal'] == 1 else 'SHORT'} @ ${st['close']:.4f} "
                       f"| Daily ATR SL: ${pos['sl']:.4f}")
                TRADE_SIGNALS.append(log)
                TRADE_SIGNALS = TRADE_SIGNALS[-50:]

    closures = tracker.manage(state)
    for sym, side, reason, pnl, exit_px in closures:
        stamp = time.strftime("%H:%M:%S")
        tag = "LONG" if side == 1 else "SHORT"
        TRADE_SIGNALS.append(f"[{stamp}] {sym} {tag} CLOSED @ ${exit_px:.4f} | P&L: {pnl:+.2f} USDT ({reason})")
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
        "tv_symbols": TV_SYMBOLS,
        "halted": tracker.halted,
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
