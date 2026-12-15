"""MIMIR-9 Phase 15: read-only public research-context provider.

Best-effort, no API keys, no orders, no database writes, and no strategy/risk
mutation. Supplies real public derivatives/orderbook context for:

* ``funding_rate``          - latest perpetual funding rate (Binance futures)
* ``open_interest``         - latest open-interest value in USD (Binance futures)
* ``orderbook_imbalance``   - top-of-book notional imbalance in [-1, 1] (Binance spot)

Research fields without a verified public source (on-chain flows, news events,
liquidations) are intentionally omitted so the intelligence layer reports them
as ``unavailable`` instead of fabricating values.
"""

from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import math
import threading
import time

import requests

FUTURES_BASE = "https://fapi.binance.com"
SPOT_BASE = "https://api.binance.com"
DEFAULT_TIMEOUT = 8.0
DEFAULT_TTL = 300.0
DEPTH_LEVELS = 50

PUBLIC_RESEARCH_FIELDS = (
    "funding_rate",
    "open_interest",
    "orderbook_imbalance",
)


def _finite(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _binance_symbol(pair):
    raw = str(pair or "").upper().replace("/", "").replace(":USDT", "")
    if not raw:
        return ""
    return raw if raw.endswith("USDT") else f"{raw}USDT"


def _get_json(url, params=None, timeout=DEFAULT_TIMEOUT):
    try:
        response = requests.get(url, params=params, timeout=timeout)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def _fetch_funding_rate(bsym, timeout=DEFAULT_TIMEOUT):
    data = _get_json(f"{FUTURES_BASE}/fapi/v1/premiumIndex",
                     {"symbol": bsym}, timeout)
    if not isinstance(data, dict):
        return None
    return _finite(data.get("lastFundingRate"))


def _fetch_open_interest(bsym, timeout=DEFAULT_TIMEOUT):
    data = _get_json(f"{FUTURES_BASE}/futures/data/openInterestHist",
                     {"symbol": bsym, "period": "5m", "limit": 1}, timeout)
    if isinstance(data, dict):
        data = [data]
    if not isinstance(data, list) or not data:
        return None
    row = data[-1]
    if not isinstance(row, dict):
        return None
    value = _finite(row.get("sumOpenInterestValue"))
    return value if value is not None and value > 0 else None


def _fetch_orderbook_imbalance(bsym, timeout=DEFAULT_TIMEOUT):
    data = _get_json(f"{SPOT_BASE}/api/v3/depth",
                     {"symbol": bsym, "limit": DEPTH_LEVELS}, timeout)
    if not isinstance(data, dict):
        return None
    bids = data.get("bids")
    asks = data.get("asks")
    if not isinstance(bids, list) or not isinstance(asks, list):
        return None
    if not bids or not asks:
        return None

    def _notional(levels):
        total = 0.0
        for level in levels:
            if not isinstance(level, (list, tuple)) or len(level) < 2:
                continue
            price = _finite(level[0])
            qty = _finite(level[1])
            if price is None or qty is None or price <= 0 or qty <= 0:
                continue
            total += price * qty
        return total

    bid_notional = _notional(bids)
    ask_notional = _notional(asks)
    denom = bid_notional + ask_notional
    if denom <= 0:
        return None
    imbalance = (bid_notional - ask_notional) / denom
    if not math.isfinite(imbalance):
        return None
    return max(-1.0, min(1.0, imbalance))


_FIELD_FETCHERS = {
    "funding_rate": _fetch_funding_rate,
    "open_interest": _fetch_open_interest,
    "orderbook_imbalance": _fetch_orderbook_imbalance,
}


def fetch_symbol_research_context(pair, timeout=DEFAULT_TIMEOUT):
    """Return available read-only research fields for one symbol.

    Individual endpoint failures are swallowed and omitted from the result.
    """
    bsym = _binance_symbol(pair)
    if not bsym:
        return {}
    out = {}
    for field, fetcher in _FIELD_FETCHERS.items():
        try:
            value = fetcher(bsym, timeout)
        except Exception:
            value = None
        if value is not None:
            out[field] = value
    return out


def fetch_research_context(pairs, timeout=DEFAULT_TIMEOUT):
    """Fetch public research context for multiple symbols concurrently."""
    unique = []
    for pair in pairs or []:
        if isinstance(pair, str) and pair and pair not in unique:
            unique.append(pair)
    if not unique:
        return {}

    result = {}
    workers = min(4, len(unique))
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(fetch_symbol_research_context, pair, timeout): pair
            for pair in unique
        }
        for future in as_completed(futures):
            pair = futures[future]
            try:
                fields = future.result()
            except Exception:
                fields = {}
            result[pair] = fields if isinstance(fields, dict) else {}
    return result


class ResearchContextCache:
    """Thread-safe, TTL-bounded cache for the public research context."""

    def __init__(self, ttl=DEFAULT_TTL, timeout=DEFAULT_TIMEOUT,
                 fetcher=None, clock=None):
        self.ttl = float(ttl)
        self.timeout = float(timeout)
        self._fetcher = fetcher or fetch_research_context
        self._clock = clock or time.time
        self._lock = threading.RLock()
        self._data = {}
        self._last_attempt = 0.0
        self._last_success = 0.0

    def snapshot(self):
        with self._lock:
            return copy.deepcopy(self._data)

    def needs_refresh(self):
        with self._lock:
            return (self._clock() - self._last_attempt) >= self.ttl

    def refresh(self, pairs):
        with self._lock:
            self._last_attempt = self._clock()
        try:
            raw = self._fetcher(list(pairs), timeout=self.timeout)
        except Exception:
            return self.snapshot()

        clean = {}
        if isinstance(raw, dict):
            for pair, fields in raw.items():
                if not isinstance(pair, str) or not isinstance(fields, dict):
                    continue
                numeric = {}
                for field in PUBLIC_RESEARCH_FIELDS:
                    value = _finite(fields.get(field))
                    if value is not None:
                        numeric[field] = value
                if numeric:
                    clean[pair] = numeric

        if clean:
            with self._lock:
                self._data = clean
                self._last_success = self._clock()
        return self.snapshot()
