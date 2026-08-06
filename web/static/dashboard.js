/* MIMIR-9 Phase 13.1: frontend logic - TradingView widget + WebSocket live updates. */

const TV_SYMBOLS = { SOL: "BINANCE:SOLUSDT", XRP: "BINANCE:XRPUSDT", ADA: "BINANCE:ADAUSDT", XLM: "BINANCE:XLMUSDT" };
const PAIRS = ["SOL", "XRP", "ADA", "XLM"];

let currentPair = "SOL";
let tvWidget = null;
let lastSignalCount = 0;

// ---------------- TradingView widget ----------------
function chartHeight() {
  const box = document.getElementById("tradingview_chart");
  return Math.max((box && box.clientHeight) || 0, 600);
}

function createWidget(pair) {
  const container = document.getElementById("tradingview_chart");
  if (!container) {
    console.error("tradingview_chart container missing");
    return;
  }
  container.innerHTML = "";
  const config = {
    "width": "100%",
    "height": chartHeight(),       // explicit pixel height so the iframe cannot collapse
    "symbol": TV_SYMBOLS[pair],
    "interval": "5",
    "timezone": "Etc/UTC",
    "theme": "dark",
    "style": "1",
    "locale": "en",
    "backgroundColor": "#08090d",
    "gridColor": "#1e2130",
    "hide_top_toolbar": false,
    "allow_symbol_change": false,
    "studies": [
      "MAExp@tv-basicstudies",   // EMA (default 20)
      "BB@tv-basicstudies",      // Bollinger Bands (20, 2)
      "RSI@tv-basicstudies"      // RSI (14) in separate pane
    ],
    "studies_overrides": {
      "moving average.ma.style": "0",
      "moving average.ma.linewidth": 1
    },
    "container_id": "tradingview_chart"
  };
  if (typeof TradingView !== "undefined") {
    tvWidget = new TradingView.widget(config);
  } else {
    container.innerHTML = '<div style="color:#7a7f8c;padding:40px;text-align:center">' +
      'TradingView widget failed to load (check internet / script src).</div>';
  }
}

// ---------------- rendering ----------------
function renderRegime(state) {
  const el = document.getElementById("regime-panel");
  el.innerHTML = "";
  PAIRS.forEach(p => {
    const s = state[p];
    const row = document.createElement("div");
    const reg = s && s.regime ? s.regime : "--";
    row.className = "regime-row " + (reg === "BULL" ? "bull" : reg === "BEAR" ? "bear" : "");
    const atr = s && s.daily_atr14 ? "ATR " + Number(s.daily_atr14).toFixed(4) : "";
    row.innerHTML = `<span class="sym">${p}</span>` +
      `<span class="regime">${reg}</span>` +
      `<span class="atr">${atr}</span>`;
    el.appendChild(row);
  });
}

function renderScanner(state) {
  const tb = document.querySelector("#scanner tbody");
  tb.innerHTML = "";
  PAIRS.forEach(p => {
    const s = state[p];
    const tr = document.createElement("tr");
    if (!s || s.rsi_5m == null) {
      tr.innerHTML = `<td>${p}</td><td>-</td><td>-</td><td>-</td>`;
    } else {
      const rsi = Number(s.rsi_5m).toFixed(1);
      const dist = Number(s.ema_dist_pct).toFixed(2) + "%";
      const reg = s.regime || "--";
      let rsiClass = "rsi-ok";
      const r = Number(s.rsi_5m);
      if (s.regime === "BULL" && r < 35) rsiClass = "rsi-fire";
      else if (s.regime === "BEAR" && r > 65) rsiClass = "rsi-fire";
      else if ((s.regime === "BULL" && r < 38) || (s.regime === "BEAR" && r > 62)) rsiClass = "rsi-amber";
      const distClass = Number(s.ema_dist_pct) >= 0 ? "dist-pos" : "dist-neg";
      const regClass = reg === "BULL" ? "regime-bull" : reg === "BEAR" ? "regime-bear" : "";
      tr.innerHTML = `<td>${p}</td>` +
        `<td class="${rsiClass}">${rsi}</td>` +
        `<td class="${distClass}">${dist}</td>` +
        `<td class="${regClass}">${reg}</td>`;
    }
    tb.appendChild(tr);
  });
}

function renderLog(signals) {
  const ul = document.getElementById("signal-log");
  ul.innerHTML = "";
  (signals || []).slice(-30).forEach(msg => {
    const li = document.createElement("li");
    li.textContent = msg;
    if (/LONG|SHORT @/.test(msg)) li.className = "signal";
    else if (/CLOSED/.test(msg)) li.className = "close";
    ul.appendChild(li);
  });
  ul.scrollTop = ul.scrollHeight;
}

function renderPositions(activePositions) {
  const tb = document.querySelector("#positions tbody");
  const empty = document.getElementById("positions-empty");
  const list = activePositions || [];
  tb.innerHTML = "";
  if (list.length === 0) {
    empty.classList.remove("hidden");
    return;
  }
  empty.classList.add("hidden");
  list.forEach(p => {
    const tr = document.createElement("tr");
    const sideClass = p.side === "LONG" ? "side-long" : "side-short";
    const pnl = Number(p.unrealized_pnl);
    const pnlClass = pnl >= 0 ? "pos" : "neg";
    tr.innerHTML = `<td>${p.pair}</td>` +
      `<td class="${sideClass}">${p.side}</td>` +
      `<td>$${Number(p.entry).toFixed(4)}</td>` +
      `<td>$${Number(p.current_price).toFixed(4)}</td>` +
      `<td class="${pnlClass}">${pnl >= 0 ? "+" : ""}${pnl.toFixed(2)}</td>`;
    tb.appendChild(tr);
  });
}

function renderMetrics(metrics, session) {
  const set = (id, txt, cls) => {
    const el = document.getElementById(id);
    el.textContent = txt;
    el.className = "m-value " + (cls || "");
  };
  if (metrics) {
    set("m-equity", "$" + Number(metrics.equity).toFixed(2));
    const open = Number(metrics.open_pnl);
    set("m-open", (open >= 0 ? "+" : "") + open.toFixed(2) + " USDT", open >= 0 ? "pos" : "neg");
    const real = Number(metrics.realized);
    set("m-realized", (real >= 0 ? "+" : "") + real.toFixed(2), real >= 0 ? "pos" : "neg");
    set("m-trades", String(metrics.trades_taken));
    set("m-win", metrics.win_rate_pct + "%");
  } else if (session) {
    set("m-equity", "$" + Number(session.total_equity).toFixed(2));
    const open = Number(session.open_pnl);
    set("m-open", (open >= 0 ? "+" : "") + open.toFixed(2) + " USDT", open >= 0 ? "pos" : "neg");
    const real = Number(session.realized_pnl);
    set("m-realized", (real >= 0 ? "+" : "") + real.toFixed(2), real >= 0 ? "pos" : "neg");
    set("m-trades", String(session.trade_count));
    set("m-win", session.win_rate + "%");
  }

  const badge = document.getElementById("status-badge");
  const breaker = document.getElementById("breaker");
  const halted = metrics ? metrics.halted : session ? session.halted : false;
  if (halted) {
    badge.textContent = "HALTED";
    badge.className = "status halted";
    breaker.classList.remove("hidden");
  } else {
    badge.textContent = "SCANNING";
    badge.className = "status scanning";
    breaker.classList.add("hidden");
  }
}

function flashScreen() {
  const ov = document.getElementById("flash-overlay");
  ov.classList.remove("flash");
  void ov.offsetWidth;   // restart animation
  ov.classList.add("flash");
}

// ---------------- live data ----------------
function onPayload(payload) {
  const state = payload.state || {};
  renderRegime(state);
  renderScanner(state);
  renderPositions(payload.active_positions);
  renderLog(payload.signals);
  renderMetrics(payload.metrics, payload.session_metrics);

  // flash AMBER when a NEW signal fires
  const n = (payload.signals || []).length;
  if (n > lastSignalCount) {
    flashScreen();
    const last = payload.signals[payload.signals.length - 1] || "";
    if (/LONG @|SHORT @/.test(last)) {
      const hit = PAIRS.find(p => last.startsWith("[" + "".slice(0) + "" + p));
      // parse the pair from the log line
      const m = last.match(/(SOL|XRP|ADA|XLM)/);
      if (m) { /* signal may be for another pair; user is alerted regardless */ }
    }
  }
  lastSignalCount = n;

  // keep clock ticking
  document.getElementById("clock").textContent = new Date().toLocaleTimeString("en-GB");
}

function connectWS() {
  const proto = location.protocol === "https:" ? "wss" : "ws";
  const ws = new WebSocket(`${proto}://${location.host}/ws`);
  ws.onmessage = ev => {
    try { onPayload(JSON.parse(ev.data)); } catch (e) { /* ignore malformed */ }
  };
  ws.onclose = () => setTimeout(connectWS, 3000);
  ws.onerror = () => ws.close();
}

// ---------------- pair switching ----------------
document.querySelectorAll(".pair-btn").forEach(btn => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".pair-btn").forEach(b => b.classList.remove("active"));
    btn.classList.add("active");
    currentPair = btn.dataset.pair;
    createWidget(currentPair);
  });
});

// ---------------- boot ----------------
function init() {
  setInterval(() => {
    document.getElementById("clock").textContent = new Date().toLocaleTimeString("en-GB");
  }, 1000);

  // wait until the chart div is in the DOM AND laid out so the iframe gets a real height
  if (typeof TradingView === "undefined") {
    console.error("TradingView is not defined - tv.js failed to load");
    const box = document.getElementById("tradingview_chart");
    if (box) box.innerHTML = '<div style="color:#f6465d;padding:40px;text-align:center">' +
      'TradingView library failed to load. Check internet connection / script src.</div>';
    return;
  }
  createWidget(currentPair);
  connectWS();
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}

window.addEventListener("resize", () => {
  if (tvWidget) {
    try { tvWidget.resize(); } catch (e) { /* ignore */ }
  }
});
