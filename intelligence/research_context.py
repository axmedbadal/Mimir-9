"""MIMIR-9 Phase 15: read-only public research-context provider.

Best-effort, no API keys, no orders, no database writes, and no strategy/risk
mutation. Supplies real public research context for:

* ``funding_rate``          - latest perpetual funding rate (Binance futures)
* ``open_interest``         - latest open-interest value in USD (Binance futures)
* ``orderbook_imbalance``   - top-of-book notional imbalance in [-1, 1] (Binance spot)
* ``onchain_flows``         - native public-chain activity/flow metrics
* ``news_events``           - recent public crypto-news items matching the asset
* ``liquidations``          - rolling Binance futures forced-order liquidations

Every value is fetched from a real public endpoint or the public Binance
futures force-order WebSocket. Failed endpoints are omitted so the intelligence
layer reports ``unavailable`` instead of fabricating values.
"""

from collections import deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import copy
import math
import re
import threading
import time
import xml.etree.ElementTree as ET
from urllib.parse import quote_plus

import requests

FUTURES_BASE = "https://fapi.binance.com"
SPOT_BASE = "https://api.binance.com"
SOLANA_RPC = "https://api.mainnet-beta.solana.com"
XRPL_RPC_HOSTS = ("https://s1.ripple.com:51234/", "https://xrplcluster.com/")
BLOCKCHAIR_BASE = "https://api.blockchair.com"
LIQUIDATION_STREAM_URL = "wss://fstream.binance.com/ws/!forceOrder@arr"

DEFAULT_TIMEOUT = 8.0
DEFAULT_TTL = 300.0
DEPTH_LEVELS = 50
NEWS_MAX_ITEMS = 5
NEWS_MAX_BYTES = 2_000_000

PUBLIC_RESEARCH_FIELDS = (
    "funding_rate",
    "open_interest",
    "orderbook_imbalance",
    "onchain_flows",
    "news_events",
    "liquidations",
)

NEWS_FEEDS = (
    ("CoinDesk", "https://www.coindesk.com/arc/outboundfeeds/rss/"),
    ("Cointelegraph", "https://cointelegraph.com/rss"),
    ("Decrypt", "https://decrypt.co/feed"),
)

NEWS_ALIASES = {
    "SOL": ("solana", "sol"),
    "XRP": ("xrp", "ripple"),
    "ADA": ("cardano", "ada"),
    "XLM": ("stellar", "xlm"),
}

NEWS_QUERIES = {
    "SOL": "Solana crypto",
    "XRP": "XRP Ripple crypto",
    "ADA": "Cardano crypto",
    "XLM": "Stellar XLM crypto",
}
GOOGLE_NEWS_RSS = "https://news.google.com/rss/search?q={query}&hl=en-US&gl=US&ceid=US:en"
HTTP_HEADERS = {"User-Agent": "Mimir-9/1.0 (public research context)"}

ONCHAIN_SOURCES = {
    "SOL": "solana_rpc",
    "XRP": "xrpl_rpc",
    "ADA": "blockchair_cardano",
    "XLM": "blockchair_stellar",
}


def _finite(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _positive_int(value):
    number = _finite(value)
    if number is None or number <= 0:
        return None
    return int(number)


def _binance_symbol(pair):
    raw = str(pair or "").upper().replace("/", "").replace(":USDT", "")
    if not raw:
        return ""
    return raw if raw.endswith("USDT") else f"{raw}USDT"


def _pair_from_binance_symbol(symbol):
    raw = str(symbol or "").upper()
    return raw[:-4] if raw.endswith("USDT") else raw


def _now_iso():
    return datetime.now(timezone.utc).isoformat()


def _iso_from_timestamp(timestamp):
    return datetime.fromtimestamp(float(timestamp), timezone.utc).isoformat()


def _get_json(url, params=None, timeout=DEFAULT_TIMEOUT):
    try:
        response = requests.get(url, params=params, timeout=timeout,
                                headers=HTTP_HEADERS)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def _post_json(url, payload, timeout=DEFAULT_TIMEOUT):
    try:
        response = requests.post(url, json=payload, timeout=timeout,
                                 headers=HTTP_HEADERS)
        response.raise_for_status()
        return response.json()
    except Exception:
        return None


def _get_bytes(url, timeout=DEFAULT_TIMEOUT):
    try:
        response = requests.get(url, timeout=timeout, headers=HTTP_HEADERS)
        response.raise_for_status()
        if len(response.content) > NEWS_MAX_BYTES:
            return None
        return response.content
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Binance derivatives / orderbook context
# ---------------------------------------------------------------------------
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
    """Return available read-only derivatives/orderbook fields for one symbol."""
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


def fetch_funding_context(pair, timeout=DEFAULT_TIMEOUT):
    """Lightweight funding-only public context (used by Phase 16 live guard)."""
    bsym = _binance_symbol(pair)
    if not bsym:
        return {}
    try:
        value = _fetch_funding_rate(bsym, timeout)
    except Exception:
        value = None
    return {"funding_rate": value} if value is not None else {}


# ---------------------------------------------------------------------------
# On-chain activity / flow context (native public chain APIs)
# ---------------------------------------------------------------------------
def _fetch_onchain_flows(pair, timeout=DEFAULT_TIMEOUT):
    """Fetch real native public-chain activity/flow metrics for one symbol.

    Metrics are intentionally explicit because the public endpoints expose
    different native windows (latest ledger, 60-second sample, or 24 hours).
    """
    raw = str(pair or "").upper().replace("/", "").replace(":USDT", "")
    symbol = raw[:-4] if raw.endswith("USDT") else raw

    if symbol == "SOL":
        data = _post_json(SOLANA_RPC, {
            "jsonrpc": "2.0", "id": 1,
            "method": "getRecentPerformanceSamples", "params": [1],
        }, timeout)
        rows = data.get("result") if isinstance(data, dict) else None
        if not isinstance(rows, list) or not rows or not isinstance(rows[-1], dict):
            return None
        row = rows[-1]
        transactions = _positive_int(row.get("numTransactions"))
        window = _positive_int(row.get("samplePeriodSecs"))
        if transactions is None or window is None:
            return None
        return {
            "source": ONCHAIN_SOURCES["SOL"],
            "metric": "transactions",
            "window_seconds": window,
            "transactions": transactions,
            "non_vote_transactions": _positive_int(row.get("numNonVoteTransactions")),
            "slot": _positive_int(row.get("slot")),
            "observed_at": _now_iso(),
        }

    if symbol == "XRP":
        result = None
        for host in XRPL_RPC_HOSTS:
            data = _post_json(host, {
                "method": "ledger",
                "params": [{
                    "ledger_index": "validated",
                    "transactions": True,
                    "expand": True,
                    "binary": False,
                }],
            }, timeout)
            if isinstance(data, dict) and data.get("result", {}).get("status") == "success":
                result = data["result"]
                break
        if not result:
            return None
        ledger = result.get("ledger") or {}
        transactions = ledger.get("transactions")
        if not isinstance(transactions, list):
            return None
        payments = 0
        volume_drops = 0
        for entry in transactions:
            body = entry.get("tx") if isinstance(entry, dict) and "tx" in entry else entry
            if not isinstance(body, dict):
                continue
            if body.get("TransactionType") != "Payment":
                continue
            amount = body.get("Amount")
            if isinstance(amount, str):
                try:
                    volume_drops += int(amount)
                    payments += 1
                except (TypeError, ValueError):
                    continue
        return {
            "source": ONCHAIN_SOURCES["XRP"],
            "metric": "latest_validated_ledger",
            "ledger_index": _positive_int(ledger.get("ledger_index")),
            "transactions": len(transactions),
            "payments": payments,
            "payment_volume_xrp": volume_drops / 1_000_000.0,
            "validated": bool(ledger.get("validated")),
            "observed_at": _now_iso(),
        }

    if symbol == "ADA":
        data = _get_json(f"{BLOCKCHAIR_BASE}/cardano/stats", timeout=timeout)
        stats = data.get("data") if isinstance(data, dict) else None
        if not isinstance(stats, dict):
            return None
        transactions = _positive_int(stats.get("transactions_24h"))
        if transactions is None:
            return None
        return {
            "source": ONCHAIN_SOURCES["ADA"],
            "metric": "transactions_24h",
            "window_seconds": 86400,
            "transactions": transactions,
            "blocks": _positive_int(stats.get("blocks_24h")),
            "observed_at": _now_iso(),
        }

    if symbol == "XLM":
        data = _get_json(f"{BLOCKCHAIR_BASE}/stellar/stats", timeout=timeout)
        stats = data.get("data") if isinstance(data, dict) else None
        if not isinstance(stats, dict):
            return None
        transactions = _positive_int(stats.get("transactions_24h"))
        if transactions is None:
            return None
        return {
            "source": ONCHAIN_SOURCES["XLM"],
            "metric": "transactions_24h",
            "window_seconds": 86400,
            "transactions": transactions,
            "operations": _positive_int(stats.get("operations_24h")),
            "successful_transactions": _positive_int(
                stats.get("successful_transactions_24h")),
            "ledgers": _positive_int(stats.get("ledgers_24h")),
            "observed_at": _now_iso(),
        }

    return None


def fetch_onchain_flows(pair, timeout=DEFAULT_TIMEOUT):
    try:
        return _fetch_onchain_flows(pair, timeout)
    except Exception:
        return None


# ---------------------------------------------------------------------------
# Public news context (RSS)
# ---------------------------------------------------------------------------
def _matches_symbol(text, pair):
    aliases = NEWS_ALIASES.get(str(pair or "").upper())
    if not aliases:
        return False
    pattern = r"\b(?:" + "|".join(re.escape(a) for a in aliases) + r")\b"
    return re.search(pattern, text or "", re.IGNORECASE) is not None


def _parse_feed(content, source_name):
    try:
        root = ET.fromstring(content)
    except ET.ParseError:
        return []
    items = []
    for item in root.findall(".//item"):
        title = (item.findtext("title") or "").strip()
        link = (item.findtext("link") or "").strip()
        published = (item.findtext("pubDate") or "").strip()
        summary = (item.findtext("description") or "").strip()
        if not title or not link:
            continue
        items.append({
            "source": source_name,
            "title": title,
            "link": link,
            "published": published or None,
            "summary": summary[:280] if summary else None,
        })
    return items


def fetch_news_events(pairs, timeout=DEFAULT_TIMEOUT):
    """Return recent real public RSS items matched to each requested asset."""
    unique = []
    for pair in pairs or []:
        raw = str(pair or "").upper().replace("/", "").replace(":USDT", "")
        symbol = raw[:-4] if raw.endswith("USDT") else raw
        if symbol and symbol not in unique:
            unique.append(symbol)
    if not unique:
        return {}

    feeds = list(NEWS_FEEDS)
    for pair in unique:
        query = NEWS_QUERIES.get(pair)
        if query:
            feeds.append((
                "Google News",
                GOOGLE_NEWS_RSS.format(query=quote_plus(query)),
            ))

    feed_items = []
    with ThreadPoolExecutor(max_workers=min(8, len(feeds))) as pool:
        futures = {
            pool.submit(_get_bytes, url, timeout): name
            for name, url in feeds
        }
        for future in as_completed(futures):
            name = futures[future]
            try:
                content = future.result()
            except Exception:
                content = None
            if content:
                feed_items.extend(_parse_feed(content, name))

    seen = set()
    deduped = []
    for item in feed_items:
        key = item["link"].lower() or item["title"].lower()
        if key in seen:
            continue
        seen.add(key)
        deduped.append(item)

    result = {}
    for pair in unique:
        matched = [
            item for item in deduped
            if _matches_symbol(item["title"] + " " + (item["summary"] or ""), pair)
        ]
        if matched:
            result[pair] = matched[:NEWS_MAX_ITEMS]
    return result


# ---------------------------------------------------------------------------
# Liquidation context (public Binance futures force-order stream)
# ---------------------------------------------------------------------------
def parse_liquidation_event(payload, now=None):
    """Parse one public ``!forceOrder@arr`` message into a real liquidation."""
    if not isinstance(payload, dict):
        return None
    order = payload.get("o") if isinstance(payload.get("o"), dict) else payload
    symbol = _pair_from_binance_symbol(order.get("s"))
    if not symbol:
        return None
    side = str(order.get("S") or "").upper()
    qty = _finite(order.get("z"))
    if qty is None or qty <= 0:
        qty = _finite(order.get("q"))
    price = _finite(order.get("ap"))
    if price is None or price <= 0:
        price = _finite(order.get("p"))
    if qty is None or qty <= 0 or price is None or price <= 0:
        return None
    timestamp = _finite(order.get("T")) or _finite(payload.get("E")) or now or time.time()
    if timestamp > 1e12:
        timestamp /= 1000.0
    return {
        "symbol": symbol,
        "side": "LONG" if side == "SELL" else "SHORT" if side == "BUY" else None,
        "notional_usd": qty * price,
        "price": price,
        "qty": qty,
        "timestamp": float(timestamp),
    }


class LiquidationTracker:
    """Thread-safe rolling aggregator for real public forced-order events."""

    def __init__(self, window_seconds=3600.0, max_events=20000):
        self.window_seconds = float(window_seconds)
        self.max_events = int(max_events)
        self._events = deque()
        self._lock = threading.RLock()
        self._connected = False
        self._connected_at = None
        self._last_event_at = None

    def _prune(self, now):
        cutoff = now - self.window_seconds
        while self._events and self._events[0]["timestamp"] < cutoff:
            self._events.popleft()
        while len(self._events) > self.max_events:
            self._events.popleft()

    def set_connected(self, connected, now=None):
        current = float(now if now is not None else time.time())
        with self._lock:
            self._connected = bool(connected)
            if connected and self._connected_at is None:
                self._connected_at = current
            if not connected:
                self._connected_at = None

    def ingest(self, payload, now=None):
        event = parse_liquidation_event(payload, now)
        if event is None:
            return False
        current = float(now if now is not None else time.time())
        with self._lock:
            self._events.append(event)
            self._prune(current)
            self._last_event_at = current
        return True

    def snapshot(self, pairs, now=None, include_empty=False):
        current = float(now if now is not None else time.time())
        wanted = {str(p).upper() for p in (pairs or []) if p}
        with self._lock:
            self._prune(current)
            events = list(self._events)
            connected = self._connected
            connected_at = self._connected_at
            last_event_at = self._last_event_at

        grouped = {}
        if include_empty and connected and wanted:
            for symbol in wanted:
                grouped[symbol] = {
                    "source": "binance_futures_forceorder",
                    "window_seconds": self.window_seconds,
                    "events": 0,
                    "long_liquidations_usd": 0.0,
                    "short_liquidations_usd": 0.0,
                    "total_liquidations_usd": 0.0,
                    "stream_connected": True,
                    "observed_at": _now_iso(),
                }

        for event in events:
            symbol = event["symbol"]
            if wanted and symbol not in wanted:
                continue
            agg = grouped.setdefault(symbol, {
                "source": "binance_futures_forceorder",
                "window_seconds": self.window_seconds,
                "events": 0,
                "long_liquidations_usd": 0.0,
                "short_liquidations_usd": 0.0,
                "total_liquidations_usd": 0.0,
                "stream_connected": connected,
                "observed_at": _now_iso(),
            })
            agg["events"] += 1
            agg["total_liquidations_usd"] += event["notional_usd"]
            if event["side"] == "LONG":
                agg["long_liquidations_usd"] += event["notional_usd"]
            elif event["side"] == "SHORT":
                agg["short_liquidations_usd"] += event["notional_usd"]

        for agg in grouped.values():
            for key in ("long_liquidations_usd", "short_liquidations_usd",
                        "total_liquidations_usd"):
                agg[key] = round(agg[key], 2)
            agg["stream_connected"] = connected
            if connected_at is not None:
                agg["stream_connected_since"] = _iso_from_timestamp(connected_at)
            if last_event_at is not None:
                agg["last_event_at"] = _iso_from_timestamp(last_event_at)
        return grouped


# ---------------------------------------------------------------------------
# Combined provider + cache
# ---------------------------------------------------------------------------
def fetch_research_context(pairs, timeout=DEFAULT_TIMEOUT):
    """Fetch all available public research context for multiple symbols."""
    unique = []
    for pair in pairs or []:
        if isinstance(pair, str) and pair and pair not in unique:
            unique.append(pair)
    if not unique:
        return {}

    result = {pair: {} for pair in unique}
    with ThreadPoolExecutor(max_workers=min(10, len(unique) * 2 + 1)) as pool:
        futures = {}
        for pair in unique:
            futures[pool.submit(fetch_symbol_research_context, pair, timeout)] = (
                "derivatives", pair)
            futures[pool.submit(fetch_onchain_flows, pair, timeout)] = (
                "onchain", pair)
        news_future = pool.submit(fetch_news_events, unique, timeout)
        for future in as_completed(futures):
            kind, pair = futures[future]
            try:
                fields = future.result()
            except Exception:
                fields = None
            if isinstance(fields, dict) and fields:
                if kind == "onchain":
                    result.setdefault(pair, {})["onchain_flows"] = fields
                else:
                    result.setdefault(pair, {}).update(fields)
        try:
            news = news_future.result()
        except Exception:
            news = {}
    for pair, items in (news or {}).items():
        if isinstance(items, list) and items:
            result.setdefault(pair, {})["news_events"] = items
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
                cleaned = {}
                for field in PUBLIC_RESEARCH_FIELDS:
                    value = fields.get(field)
                    if field in ("funding_rate", "open_interest",
                                 "orderbook_imbalance"):
                        value = _finite(value)
                    elif field in ("onchain_flows", "liquidations"):
                        value = value if isinstance(value, dict) and value else None
                    elif field == "news_events":
                        value = value if isinstance(value, list) and value else None
                    if value is not None:
                        cleaned[field] = value
                if cleaned:
                    clean[pair] = cleaned

        if clean:
            with self._lock:
                self._data = clean
                self._last_success = self._clock()
        return self.snapshot()
