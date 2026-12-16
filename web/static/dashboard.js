/* MIMIR-9 Phase 13.8: Bloomberg-style multi-pane chart (lightweight-charts v5) + WebSocket. */

const BINANCE_SYMBOLS = { SOL: "SOLUSDT", XRP: "XRPUSDT", ADA: "ADAUSDT", XLM: "XLMUSDT" };
const PAIRS = ["SOL", "XRP", "ADA", "XLM"];

let currentPair = "SOL";
let lastSignalText = null;
let signalsInitialized = false;
let chart = null;
let candleSeries = null;
let emaSeries = null;
let volumeSeries = null;
let bbUpperSeries = null;
let bbLowerSeries = null;
let rsiSeries = null;
let zscoreSeries = null;

// ---------------- self-hosted chart ----------------
function createChart() {
  const el = document.getElementById("real_chart");
  if (!el) {
    console.error("real_chart container missing");
    return;
  }
  if (typeof LightweightCharts === "undefined") {
    el.innerHTML = '<div style="color:#f6465d;padding:40px;text-align:center">' +
      "lightweight-charts library failed to load.</div>";
    return;
  }
  chart = LightweightCharts.createChart(el, {
    layout: {
      background: { color: "#08090d" },
      textColor: "#8a8fa8",
      panes: { separatorColor: "#1e2130", separatorHoverColor: "#2a2e3d" }
    },
    grid: { vertLines: { color: "#1e2130" }, horzLines: { color: "#1e2130" } },
    timeScale: { borderColor: "#1e2130", timeVisible: true },
    rightPriceScale: { borderColor: "#1e2130" },
    width: el.clientWidth,
    height: el.clientHeight
  });

  // ---- MAIN PANE (index 0): candles + overlays ----
  candleSeries = chart.addSeries(LightweightCharts.CandlestickSeries, {
    upColor: "#00e676", downColor: "#ff5252",
    borderVisible: false, wickUpColor: "#00e676", wickDownColor: "#ff5252"
  });
  emaSeries = chart.addSeries(LightweightCharts.LineSeries, { color: "#f0b90b", lineWidth: 2 });
  bbUpperSeries = chart.addSeries(LightweightCharts.LineSeries, {
    color: "rgba(245, 158, 11, 0.3)", lineWidth: 1, lineStyle: 2
  });
  bbLowerSeries = chart.addSeries(LightweightCharts.LineSeries, {
    color: "rgba(245, 158, 11, 0.3)", lineWidth: 1, lineStyle: 2
  });

  // Volume histogram on a separate right-side price scale, in the lower band of the main pane
  volumeSeries = chart.addSeries(LightweightCharts.HistogramSeries, {
    priceScaleId: "volume",
    priceFormat: { type: "volume" }
  });
  volumeSeries.priceScale().applyOptions({ scaleMargins: { top: 0.82, bottom: 0 } });

  // ---- BOTTOM PANE 1 (RSI) ----
  const rsiPane = chart.addPane(false);
  rsiPane.setStretchFactor(0.16);
  rsiSeries = chart.addSeries(LightweightCharts.LineSeries, {
    color: "#38bdf8", lineWidth: 2
  }, rsiPane.paneIndex());
  rsiSeries.priceScale().applyOptions({ scaleMargins: { top: 0.1, bottom: 0.1 } });
  rsiSeries.createPriceLine({ price: 35, color: "rgba(255, 82, 82, 0.5)", lineWidth: 1, lineStyle: 2 });
  rsiSeries.createPriceLine({ price: 65, color: "rgba(255, 82, 82, 0.5)", lineWidth: 1, lineStyle: 2 });

  // ---- BOTTOM PANE 2 (Z-Score) ----
  const zscorePane = chart.addPane(false);
  zscorePane.setStretchFactor(0.16);
  zscoreSeries = chart.addSeries(LightweightCharts.LineSeries, {
    color: "#a78bfa", lineWidth: 2
  }, zscorePane.paneIndex());
  zscoreSeries.priceScale().applyOptions({ scaleMargins: { top: 0.1, bottom: 0.1 } });
  zscoreSeries.createPriceLine({ price: 2.0, color: "rgba(255, 82, 82, 0.5)", lineWidth: 1, lineStyle: 2 });
  zscoreSeries.createPriceLine({ price: -2.0, color: "rgba(0, 230, 118, 0.5)", lineWidth: 1, lineStyle: 2 });

  loadPair(currentPair);
}

async function loadPair(pair, fit = true) {
  try {
    const res = await fetch(`/api/klines/${BINANCE_SYMBOLS[pair]}`);
    if (!res.ok) throw new Error("HTTP " + res.status);
    const data = await res.json();

    candleSeries.setData(data.candles);
    emaSeries.setData(data.ema);
    bbUpperSeries.setData(data.bb_upper);
    bbLowerSeries.setData(data.bb_lower);

    // map volume by timestamp so NaN-skipped/uneven series stay aligned
    const volByTime = new Map((data.volume || []).map(v => [v.time, v.value]));
    const vol = (data.candles || []).map(c => {
      const v = volByTime.has(c.time) ? volByTime.get(c.time) : 0;
      return {
        time: c.time,
        value: v,
        color: c.close >= c.open ? "rgba(0, 230, 118, 0.35)" : "rgba(255, 82, 82, 0.25)"
      };
    });
    volumeSeries.setData(vol);

    rsiSeries.setData(data.rsi);
    zscoreSeries.setData(data.zscore);
    if (fit) chart.timeScale().fitContent();
  } catch (e) {
    console.error("klines load failed:", e);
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

function renderIntelligence(intel) {
  const el = document.getElementById("intel-panel");
  if (!el) return;
  el.innerHTML = "";
  const symbols = (intel && intel.symbols) || {};
  const pairs = PAIRS.filter(p => symbols[p]);
  if (!pairs.length) {
    const empty = document.createElement("div");
    empty.className = "intel-empty";
    empty.textContent = "No intelligence snapshot yet";
    el.appendChild(empty);
    return;
  }
  const triggerLabels = {
    long_pullback_trigger: "LONG PULLBACK TRIGGER (info only)",
    short_pullback_trigger: "SHORT PULLBACK TRIGGER (info only)",
    none: "No active trigger",
    unknown: "Data unavailable"
  };
  const compactUsd = v => {
    const n = Number(v);
    if (!Number.isFinite(n)) return "--";
    return "$" + new Intl.NumberFormat("en-US", {
      notation: "compact", maximumFractionDigits: 2
    }).format(n);
  };

  pairs.forEach(p => {
    const c = symbols[p];
    const row = document.createElement("div");
    row.className = "intel-row";

    const rc = c.research_context || {};
    const rcVal = field => rc[field] && rc[field].status === "available"
      ? rc[field].value : null;
    const research = [];
    const funding = rcVal("funding_rate");
    if (funding != null) research.push(`Funding: ${(Number(funding) * 100).toFixed(4)}%`);
    const oi = rcVal("open_interest");
    if (oi != null) research.push(`Open interest: ${compactUsd(oi)}`);
    const imbalance = rcVal("orderbook_imbalance");
    if (imbalance != null) research.push(`Orderbook imbalance: ${Number(imbalance).toFixed(3)}`);
    const onchain = rcVal("onchain_flows");
    if (onchain) {
      if (onchain.metric === "latest_validated_ledger") {
        research.push(`On-chain: ${onchain.transactions} TX latest ledger, ` +
          `${onchain.payments} payments, ${Number(onchain.payment_volume_xrp).toLocaleString()} XRP`);
      } else if (onchain.window_seconds === 60) {
        research.push(`On-chain: ${Number(onchain.transactions).toLocaleString()} TX/60s`);
      } else if (onchain.window_seconds === 86400) {
        research.push(`On-chain: ${Number(onchain.transactions).toLocaleString()} TX/24h`);
      } else {
        research.push(`On-chain: ${onchain.transactions} TX (${onchain.metric || "metric"})`);
      }
    }
    const news = rcVal("news_events");
    if (news) {
      research.push(`News: ${news.length} matched item(s)`);
      if (news[0] && news[0].title) research.push(`  ${news[0].title}`);
    }
    const liq = rcVal("liquidations");
    if (liq) {
      research.push(`Liquidations: ${compactUsd(liq.total_liquidations_usd)} ` +
        `(${liq.events} events/${Math.round(liq.window_seconds / 60)}m)`);
    }
    const researchAvailable = Object.keys(rc).filter(
      field => rc[field] && rc[field].status === "available").length;
    row.title = [...(c.evidence || []).map(e => e.detail), "", ...research].join("\n");

    const left = document.createElement("div");
    left.className = "intel-main";
    const sym = document.createElement("span");
    sym.className = "intel-sym";
    sym.textContent = p;
    const state = document.createElement("span");
    const t = (c.trigger && c.trigger.state) || "unknown";
    state.textContent = triggerLabels[t] || t;
    state.className = "intel-state " +
      (t === "long_pullback_trigger" ? "bull" : t === "short_pullback_trigger" ? "bear" : "muted");
    left.appendChild(sym);
    left.appendChild(state);

    const right = document.createElement("div");
    right.className = "intel-tags";
    const reg = c.regime || "--";
    const regTag = document.createElement("span");
    regTag.className = "intel-tag " + (reg === "BULL" ? "bull" : reg === "BEAR" ? "bear" : "");
    regTag.textContent = reg;
    right.appendChild(regTag);
    if (c.high_vol_mode === true) {
      const hv = document.createElement("span");
      hv.className = "intel-tag warn";
      hv.textContent = "HIGH VOL";
      right.appendChild(hv);
    }
    const dq = c.data_quality || {};
    if (dq.status && dq.status !== "ok") {
      const dqTag = document.createElement("span");
      dqTag.className = "intel-tag warn";
      dqTag.textContent = dq.status.toUpperCase();
      right.appendChild(dqTag);
    }
    if (dq.stale === true) {
      const st = document.createElement("span");
      st.className = "intel-tag warn";
      st.textContent = "STALE";
      right.appendChild(st);
    }
    if (Object.keys(rc).length) {
      const dataTag = document.createElement("span");
      dataTag.className = "intel-tag " +
        (researchAvailable === 6 ? "bull" : researchAvailable > 0 ? "warn" : "");
      dataTag.textContent = `DATA ${researchAvailable}/6`;
      dataTag.title = research.join("\n") || "Research context unavailable";
      right.appendChild(dataTag);
    }
    row.appendChild(left);
    row.appendChild(right);
    el.appendChild(row);
  });
  const note = document.createElement("div");
  note.className = "intel-note";
  const changes = intel.changes || {};
  if (changes.available && changes.events && changes.events.length) {
    note.textContent = `Read-only · ${changes.events.length} change(s): ` +
      changes.events.map(e => `${e.pair} ${e.field} ${e.from}→${e.to}`).join(", ");
  } else {
    note.textContent = "Read-only research context — never places orders";
  }
  el.appendChild(note);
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
    const isPartial = p.status === "partial";
    const size = p.size != null ? `$${Number(p.size).toFixed(2)}` : "--";
    const sl = p.sl != null ? `$${Number(p.sl).toFixed(4)}` : "--";
    const tp = p.target != null ? `$${Number(p.target).toFixed(4)}` : "--";
    const badge = isPartial
      ? `<span class="badge-partial" title="50% banked ${Number(p.partial_pnl).toFixed(2)} USDT, SL at breakeven">50%</span>`
      : "";
    const btns = isPartial
      ? `<span class="badge-partial" title="50% already banked">DONE</span>`
      : `<button class="take-btn" data-pair="${p.pair}" title="Bank 50% profit now">50%</button>`;
    const closeBtn = `<button class="close-btn" data-pair="${p.pair}" title="Close entire position at live price">CLOSE</button>`;
    tr.innerHTML = `<td>${p.pair}${badge}</td>` +
      `<td class="${sideClass}">${p.side}</td>` +
      `<td>$${Number(p.entry).toFixed(4)}</td>` +
      `<td>$${Number(p.current_price).toFixed(4)}</td>` +
      `<td class="sl-cell">${sl}</td>` +
      `<td class="tp-cell">${tp}</td>` +
      `<td>${size}</td>` +
      `<td class="${pnlClass}">${pnl >= 0 ? "+" : ""}${pnl.toFixed(2)}</td>` +
      `<td>${btns}</td>` +
      `<td>${closeBtn}</td>`;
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
    else if (/50% closed/.test(msg)) li.className = "partial";
    else if (/CLOSED/.test(msg)) li.className = "close";
    ul.appendChild(li);
  });
  ul.scrollTop = ul.scrollHeight;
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
  renderIntelligence(payload.intelligence);
  renderPositions(payload.active_positions);
  renderLog(payload.signals);
  renderMetrics(payload.metrics, payload.session_metrics);

  // flash AMBER when a NEW signal fires (compare newest entry text because
  // the server caps the log length, so a length check stops working at 50)
  const sigs = payload.signals || [];
  const newest = sigs.length ? sigs[sigs.length - 1] : null;
  if (!signalsInitialized) {
    signalsInitialized = true;
    lastSignalText = newest;
  } else if (newest && newest !== lastSignalText) {
    flashScreen();
    lastSignalText = newest;
  } else if (newest !== lastSignalText) {
    lastSignalText = newest;
  }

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
    if (chart) loadPair(currentPair, true);
  });
});

// ---------------- take partial profit ----------------
async function takePartial(pair, btn) {
  btn.disabled = true;
  btn.textContent = "…";
  try {
    const res = await fetch(`/api/partial/${pair}`, { method: "POST" });
    const data = await res.json();
    if (data.ok) {
      btn.textContent = "DONE";
      btn.className = "badge-partial";
      btn.title = "50% banked";
    } else {
      btn.disabled = false;
      btn.textContent = "50%";
      console.error("take partial failed:", data.error);
    }
  } catch (e) {
    btn.disabled = false;
    btn.textContent = "50%";
    console.error("take partial error:", e);
  }
}

async function closePosition(pair, btn) {
  btn.disabled = true;
  btn.textContent = "…";
  try {
    const res = await fetch(`/api/close/${pair}`, { method: "POST" });
    const data = await res.json();
    if (!data.ok) {
      btn.disabled = false;
      btn.textContent = "CLOSE";
      console.error("close failed:", data.error);
    }
  } catch (e) {
    btn.disabled = false;
    btn.textContent = "CLOSE";
    console.error("close error:", e);
  }
}

document.addEventListener("click", ev => {
  const takeBtn = ev.target.closest(".take-btn");
  if (takeBtn) {
    takePartial(takeBtn.dataset.pair, takeBtn);
    return;
  }
  const closeBtn = ev.target.closest(".close-btn");
  if (closeBtn) closePosition(closeBtn.dataset.pair, closeBtn);
});

// ---------------- resize ----------------
function setupResize() {
  const el = document.getElementById("real_chart");
  if (!el || typeof ResizeObserver === "undefined") return;
  new ResizeObserver(() => {
    if (chart) chart.applyOptions({ width: el.clientWidth, height: el.clientHeight });
  }).observe(el);
}

// ---------------- boot ----------------
function init() {
  setInterval(() => {
    document.getElementById("clock").textContent = new Date().toLocaleTimeString("en-GB");
  }, 1000);

  createChart();
  setupResize();
  connectWS();
  // keep candles/indicators fresh without resetting the user's zoom/pan
  setInterval(() => {
    if (chart && currentPair) loadPair(currentPair, false);
  }, 30000);
}

if (document.readyState === "loading") {
  document.addEventListener("DOMContentLoaded", init);
} else {
  init();
}
