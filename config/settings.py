"""MIMIR-9: Central configuration. All paths relative to repo root."""

import os

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODEL_DIR = os.path.join(BASE_DIR, "models")
LOG_DIR = os.path.join(BASE_DIR, "logs")
DB_PATH = os.path.join(BASE_DIR, "tracking", "mimir.db")
ORACLE_PATH = os.path.join(MODEL_DIR, "oracle.pt")

EXCHANGE = "binance"
EXCHANGE_OPTIONS = {"defaultType": "spot", "enableRateLimit": True, "timeout": 30000}

SYMBOLS = ["SOL/USDT", "XRP/USDT", "ADA/USDT", "XLM/USDT"]
SYMBOL_LABEL = {"SOL/USDT": "SOL", "XRP/USDT": "XRP", "ADA/USDT": "ADA", "XLM/USDT": "XLM"}
SYMBOL_ALT = {s: s for s in SYMBOLS}

TIMEFRAME = "5m"          # primary candle = EXECUTION chart (Phase 11)
MACRO_TIMEFRAME = "1d"    # macro candle = ALPHA chart (Daily regime, Phase 11)

# Data fetch
OHLCV_LIMIT = 1000        # candles per fetch page
TOTAL_CANDLES = 54000     # 5m candles (~6.3 months; ~52,560 needed for 6 months)
MACRO_CANDLES = 450       # 1d macro candles (~15 months, enough for EMA20/ATR14 warmup)

# Feature engineering
BB_PERIOD = 20
BB_STD = 2.0
ATR_PERIOD = 10
RSI_PERIOD = 14
VOLUME_DELTA_WINDOW = 50
LIQ_STD_WINDOW = 20
EMA_IE = [8, 21, 50, 100, 200]      # intraday EMAs
MACRO_EMA_FAST = 50
MACRO_EMA_SLOW = 200
HMM_STATES = 2
Z_HIGHVOL = 1.4
Z_LOWVOL = 1.4
RSI_LONG_MAX = 38
RSI_SHORT_MIN = 62
TIME_STOP = 60

# Phase 11 institutional execution (alpha daily / execution 5m)
DAILY_EMA = 20            # Daily EMA(20) defines the regime
DAILY_ATR_PERIOD = 14     # Daily ATR(14) for risk sizing
EXEC_RSI_LONG = 35        # 5M RSI drop threshold for LONG pullback entry
EXEC_RSI_SHORT = 65       # 5M RSI spike threshold for SHORT pullback entry
EXEC_EMA = 20             # 5M EMA(20) = pullback touch level
EXEC_SL_DAILY_ATR = 1.5   # SL = 1.5x DAILY ATR (give the daily trend room)
EXEC_SCALE_OUT_FRACTION = 0.5  # bank 50% at entry +/- SL band; runner stays open
EXEC_TRAIL_DAILY_ATR = 2.0  # trail 2x DAILY ATR behind post-entry HH/LL
EXEC_TRAIL_ACTIVATE_ATR = 2.0  # enable trail after 2x DAILY ATR favorable excursion
EXEC_REGIME_STRONG_ATR = 1.0  # Agent1: price must be > 1 Daily ATR from EMA20
EXEC_ATR_EXPAND_MIN = 0.8     # Agent3: veto if Daily ATR ratio < 0.8 (shrinking)
EXEC_CONSENSUS = 0.65

# Chandelier exit (1h)
CHANDELIER_PERIOD = 22
CHANDELIER_MULT = 3.0
ATR_INIT_MULT = 2.0      # initial risk stop = ATR * ATR_INIT_MULT

# Oracle / ML
LOOKBACK = 10
ORACLE_LABEL_HORIZON = 6   # predict sign(close[t+h] > close[t]); 1-bar sign is pure noise
D_MODEL = 64
N_HEADS = 4
D_FF = 128
DROPOUT = 0.4
N_TRANSFORMER_LAYERS = 2
EPOCHS = 200
EARLY_STOP_PATIENCE = 10
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.15

# Walk forward (5m candles)
WALK_TRAIN_CANDLES = 20000  # ~10 weeks of 5m
WALK_TEST_CANDLES = 2000    # ~1 week of 5m
WALK_STEP_CANDLES = 2000

# Risk
BASE_SLIPPAGE = 0.0005
SLIPPAGE_VOL_PENALTY = 0.001
CORRELATION_LIMIT = 0.7
DAILY_HALT = -0.03
MAX_DRAWDOWN_HALT = -0.12
INITIAL_CAPITAL = 100_000.0

# Council
CONSENSUS_THRESHOLD = 0.55
ML_MIN_P = 0.55       # hard Oracle approval gate: skip any hypothesis with P(win) < this
VOL_SURGE_MULT = 1.5       # impulse-validation volume vs its 20-bar average
LIQ_VETO_FRAC = 0.5        # veto entries when volume falls below this fraction of normal
ATR_SPREAD_VETO = EXEC_ATR_EXPAND_MIN  # veto shrinking volatility below this ATR ratio

# Trading costs (taker+maker realistic spot)
FEE_RATE = 0.001         # 0.1% taker on binance

# ---------------------------------------------------------------------------
# Phase 12: live paper deployment (Binance USDT-M TESTNET, futures, no council)
# ---------------------------------------------------------------------------
# Provide keys via env vars (never hardcode secrets):
#   BINANCE_TESTNET_API_KEY, BINANCE_TESTNET_SECRET
# If empty, the paper trader runs in local SIM mode (no real testnet orders).
BINANCE_TESTNET_API_KEY = os.environ.get("BINANCE_TESTNET_API_KEY", "")
BINANCE_TESTNET_SECRET = os.environ.get("BINANCE_TESTNET_SECRET", "")
BINANCE_TESTNET_URL = "https://testnet.binancefuture.com/fapi/v1"   # USDT-M futures testnet

PAPER_POSITION_USD = 10.0      # 10 USDT notional per trade (execution test, not P&L)
PAPER_START_BALANCE = 10_000.0  # paper equity reference for session metrics
PAPER_SCAN_SECONDS = 5         # 5M scan cadence (spec: every 5 seconds)
DAILY_REFRESH_SECONDS = 4 * 3600   # 1D regime refresh cadence for paper_trader (every 4 hours)
REGIME_LOCK_SECONDS = 3600     # web engine: locked daily regime recompute cadence (1 hour)
REGIME_FLIP_COOLDOWN = 3600    # tracker/paper_trader: no re-entry after a regime-flip exit (1 hour)
PAPER_CIRCUIT_BREAKER_USD = -50.0  # halt paper session below this daily P&L
PAPER_SL_DAILY_ATR = 1.5       # SL = 1.5 x DAILY ATR (same as backtest exit)
PAPER_SLIPPAGE_RATE = BASE_SLIPPAGE  # assumed market-order slippage in paper fills

# ---------------------------------------------------------------------------
# Phase 14.2: risk hardening (concurrency, correlation, vol-conditioned params)
# ---------------------------------------------------------------------------
# Portfolio-level limits (SOL/XRP/ADA/XLM are 0.8+ correlated => effectively 1 bet x4)
MAX_CONCURRENT_POSITIONS = 2          # at most 2 positions open at once across the universe
CORRELATION_VETO_THRESHOLD = 0.7      # veto a new entry vs an open position above this corr
CORR_RETURN_WINDOW = 20               # rolling window (5m log-returns) for the veto

# Volatility-conditioned execution: when daily ATR% sits in the top 20% of its
# rolling 20-day range, widen the RSI triggers and the SL to avoid churn.
ATR_HIGHVOL_LOOKBACK = 20             # daily candles for the ATR% range
ATR_HIGHVOL_QUANTILE = 0.80           # top 20% of the range => high-vol mode
ATR_HIGHVOL_WINDOW_5M = 5760          # 20 daily x 288 5m bars (causal rolling window)
EXEC_RSI_LONG_HIGHVOL = 30            # RSI long trigger in high-vol mode (default 35)
EXEC_RSI_SHORT_HIGHVOL = 70           # RSI short trigger in high-vol mode (default 65)
EXEC_SL_DAILY_ATR_HIGHVOL = 2.0       # SL multiplier in high-vol mode (default 1.5)

# Circuit breakers
DAILY_HALT_PCT = -0.05                # halt when daily P&L < -5% of starting equity
MAX_DD_HALT_PCT = -0.15               # halt when peak-to-trough equity drawdown > -15%

# Phase 15 read-only public research context (best-effort, no API keys)
RESEARCH_CONTEXT_REFRESH_SECONDS = 300
RESEARCH_CONTEXT_TIMEOUT_SECONDS = 8.0
LIQUIDATION_WINDOW_SECONDS = 3600
LIQUIDATION_RECONNECT_SECONDS = 5
LIQUIDATION_STREAM_URL = "wss://fstream.binance.com/ws/!forceOrder@arr"

# Live market-data freshness (Phase A hardening): successful refreshes only
# advance updated/last_market_data_at; failures mark data stale and block entries.
MARKET_DATA_STALE_SECONDS = 60
MARKET_DATA_MAX_BAR_AGE_SECONDS = 900

# ---------------------------------------------------------------------------
# Phase 16: research-conditioned risk filters (entry vetoes only, config-gated)
# ---------------------------------------------------------------------------
# Master switch: enabled after walk-forward validation (scripts/run_phase16.py):
# baseline 32 trades / -2.14% / PF 0.75 / DD -7.13% vs filtered 28 trades /
# +1.34% / PF 1.141 / DD -5.27% (real cached 5m data + real funding history,
# unified scale-out/trailing execution model).
# Set False to restore exact Phase 11/14.2 baseline behavior.
PHASE16_ENABLED = True
# Funding-regime alignment: withdraw new LONG entries when the latest Binance
# funding rate is negative and new SHORT entries when it is positive. Rates are
# per-8h (0.0001 = 0.01%). Missing funding data fails OPEN (never blocks).
PHASE16_FUNDING_FILTER_ENABLED = True
PHASE16_FUNDING_LONG_MIN = 0.0
PHASE16_FUNDING_SHORT_MAX = 0.0
# Liquidation-cascade veto: live-only (no keyless historical liquidation tape),
# therefore NOT walk-forward validated; disabled by default. Requires the
# public force-order stream and fails OPEN when the stream is not connected.
PHASE16_LIQUIDATION_FILTER_ENABLED = False
PHASE16_LIQUIDATION_CASCADE_USD = 5_000_000.0

for d in (DATA_DIR, MODEL_DIR, LOG_DIR):
    os.makedirs(d, exist_ok=True)