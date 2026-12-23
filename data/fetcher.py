"""Real market data layer for MIMIR-9. Fetches REAL OHLCV via ccxt (no synthetic data)."""

import os
import time
import re
import ccxt
import pandas as pd
import numpy as np
import requests

import sys
import os.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import settings


def _new_exchange():
    options = dict(settings.EXCHANGE_OPTIONS)
    default_type = options.get("defaultType")
    ex = getattr(ccxt, settings.EXCHANGE)(options)
    if default_type:
        ex.options["defaultType"] = default_type
    return ex


def fetch_ohlcv(symbol, timeframe=settings.TIMEFRAME, limit=settings.OHLCV_LIMIT,
                since=None, cache=True):
    """Fetch real OHLCV. Returns DataFrame indexed by UTC timestamp (dt).

    Paginates FORWARD from the request window start. When no `since` is given we
    compute ts_start = now - N*candle_ms so we always land the most recent N candles.
    """
    if limit is None or limit <= 0:
        raise ValueError("limit must be a positive integer")

    explicit_since = since is not None
    # candle interval in ms for the requested timeframe
    parts = list(map(int, re.findall(r"[0-9]+(?=[smhdwMy])", timeframe)))
    unit = timeframe[-1]
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800, "M": 2592000, "y": 31536000}[unit]
    candle_ms = (parts[0] if parts else 1) * mult * 1000

    if since is None:
        now_ms = int(time.time() * 1000)
        since = now_ms - (limit + 100) * candle_ms  # request a bit extra past the window

    since_key = f"_since{int(since)}" if explicit_since else ""
    cache_path = os.path.join(
        settings.DATA_DIR,
        f"{symbol.replace('/', '_')}_{timeframe}_{limit}{since_key}.csv")
    if cache and os.path.exists(cache_path):
        try:
            df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
            if time.time() - os.path.getmtime(cache_path) < 6 * 3600 and len(df):
                return df
        except (OSError, ValueError, pd.errors.ParserError, pd.errors.EmptyDataError) as e:
            print(f"[fetcher] ignoring unreadable cache {cache_path}: {type(e).__name__} {e}")

    ex = _new_exchange()
    all_rows = []
    current_since = int(since)
    # Binance spot/futures klines cap: limit per request must be <= 1000.
    page = min(1000, int(limit))
    max_pages = (limit + page - 1) // page + 5
    for _ in range(max_pages):
        if len(all_rows) >= limit:
            break
        rows = ex.fetch_ohlcv(symbol, timeframe, since=current_since, limit=page)
        if not rows:
            break
        last_ts = int(rows[-1][0])
        if last_ts < current_since:
            raise RuntimeError(
                f"Exchange did not advance pagination for {symbol} {timeframe}; "
                "aborting to avoid an infinite loop")
        all_rows.extend(rows)
        current_since = last_ts + 1
        time.sleep(ex.rateLimit / 1000.0)
    if not all_rows:
        raise RuntimeError(f"No OHLCV data returned for {symbol} {timeframe}")
    df = pd.DataFrame(all_rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    for col in ("open", "high", "low", "close", "volume"):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.replace([np.inf, -np.inf], np.nan).dropna()
    df = df[(df[["open", "high", "low", "close"]] > 0).all(axis=1)]
    df = df[df["high"] >= df["low"]]
    if df.empty:
        raise RuntimeError(f"No valid OHLCV rows returned for {symbol} {timeframe}")
    df = df.drop_duplicates(subset="ts").set_index("ts").sort_index()
    df = df.iloc[-limit:]
    if cache:
        df.to_csv(cache_path)
    return df


def _swap_symbol(symbol):
    """Map spot symbol to perpetual swap symbol for funding/OI endpoints."""
    base, quote = symbol.split("/")
    return f"{base}/{quote}:{quote}"


def fetch_funding_history(symbol, start_ms=None, end_ms=None, timeout=15.0):
    """Fetch settled Binance USDT-M funding-rate history (public, keyless).

    Used by the Phase 16 walk-forward filter validation.  Returns a DataFrame
    indexed by UTC funding timestamp with column ``fundingRate``.  Empty
    DataFrame on no data; raises on HTTP/network errors so callers can decide
    whether to fail open.
    """
    pair = str(symbol).replace("/", "").upper()
    rows = []
    cursor = int(start_ms) if start_ms is not None else None
    end = int(end_ms) if end_ms is not None else None
    url = "https://fapi.binance.com/fapi/v1/fundingRate"
    for _ in range(20):
        params = {"symbol": pair, "limit": 1000}
        if cursor is not None:
            params["startTime"] = cursor
        if end is not None:
            params["endTime"] = end
        resp = requests.get(url, params=params, timeout=timeout)
        resp.raise_for_status()
        page = resp.json()
        if not isinstance(page, list) or not page:
            break
        rows.extend(page)
        last_ts = int(page[-1]["fundingTime"])
        if len(page) < 1000:
            break
        if end is not None and last_ts >= end:
            break
        next_cursor = last_ts + 1
        if cursor is not None and next_cursor <= cursor:
            break
        cursor = next_cursor
    if not rows:
        return pd.DataFrame(columns=["fundingRate"])
    clean = []
    for row in rows:
        try:
            clean.append((int(row["fundingTime"]), float(row["fundingRate"])))
        except (KeyError, TypeError, ValueError):
            continue
    if not clean:
        return pd.DataFrame(columns=["fundingRate"])
    df = pd.DataFrame(clean, columns=["ts", "fundingRate"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.drop_duplicates(subset="ts").set_index("ts").sort_index()
    return df[["fundingRate"]]


def fetch_funding_rates(symbol, limit=100):
    """Real funding rates (swap endpoint). Returns DataFrame or None if unavailable."""
    try:
        ex = _new_exchange()
        fr = ex.fetch_funding_rate_history(_swap_symbol(symbol), limit=limit)
        df = pd.DataFrame(fr)
        if df.empty or "fundingRate" not in df:
            return None
        df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("ts").sort_index()
        return df[["fundingRate"]]
    except Exception as e:
        print(f"[fetcher] funding unavailable: {type(e).__name__} {str(e)[:120]}")
        return None


def fetch_open_interest(symbol, limit=100):
    """Real open interest (swap endpoint). Returns DataFrame or None if unavailable."""
    try:
        ex = _new_exchange()
        oi = ex.fetch_open_interest_history(_swap_symbol(symbol), settings.TIMEFRAME, limit=limit)
        df = pd.DataFrame(oi)
        if df.empty or "openInterestValue" not in df:
            return None
        df["ts"] = pd.to_datetime(df["timestamp"], unit="ms", utc=True)
        df = df.set_index("ts").sort_index()
        return df[["openInterestValue"]]
    except Exception as e:
        print(f"[fetcher] open interest unavailable: {type(e).__name__} {str(e)[:120]}")
        return None


def load_multi_timeframe(symbol, cache=True):
    """Fetch primary (TIMEFRAME) + macro (MACRO_TIMEFRAME). Returns {'df', 'macro'}."""
    df = fetch_ohlcv(symbol, settings.TIMEFRAME, settings.TOTAL_CANDLES, cache=cache)
    macro = fetch_ohlcv(symbol, settings.MACRO_TIMEFRAME,
                        settings.MACRO_CANDLES, cache=cache)
    return {"df": df, "macro": macro}


if __name__ == "__main__":
    import rich
    from rich.console import Console
    console = Console()
    symbol = settings.SYMBOLS[0]
    console.print(f"[bold cyan]Fetching real {symbol} {settings.TIMEFRAME} data via ccxt...[/]")
    data = load_multi_timeframe(symbol)
    df = data["df"]
    console.print(f"[green]Got {len(df):,} real {settings.TIMEFRAME} candles[/] | {df.index[0]} -> {df.index[-1]}")
    print(df.tail(5).round(4))
