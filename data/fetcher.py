"""Real market data layer for MIMIR-9. Fetches REAL OHLCV via ccxt (no synthetic data)."""

import os
import time
import re
import ccxt
import pandas as pd
import numpy as np

import sys
import os.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import settings


def _new_exchange():
    ex = getattr(ccxt, settings.EXCHANGE)({"enableRateLimit": True, "timeout": 30000})
    if settings.EXCHANGE_OPTIONS.get("defaultType"):
        ex.options["defaultType"] = settings.EXCHANGE_OPTIONS["defaultType"]
    return ex


def fetch_ohlcv(symbol, timeframe=settings.TIMEFRAME, limit=settings.OHLCV_LIMIT,
                since=None, cache=True):
    """Fetch real OHLCV. Returns DataFrame indexed by UTC timestamp (dt).

    Paginates FORWARD from the request window start. When no `since` is given we
    compute ts_start = now - N*candle_ms so we always land the most recent N candles.
    """
    cache_path = os.path.join(settings.DATA_DIR, f"{symbol.replace('/', '_')}_{timeframe}_{limit}.csv")
    if cache and os.path.exists(cache_path):
        df = pd.read_csv(cache_path, index_col=0, parse_dates=True)
        if time.time() - os.path.getmtime(cache_path) < 6 * 3600:
            return df
    ex = _new_exchange()
    # candle interval in ms for the requested timeframe
    parts = list(map(int, re.findall(r"[0-9]+(?=[smhdwMy])", timeframe)))
    unit = timeframe[-1]
    mult = {"s": 1, "m": 60, "h": 3600, "d": 86400, "w": 604800, "M": 2592000, "y": 31536000}[unit]
    candle_ms = (parts[0] if parts else 1) * mult * 1000

    if since is None:
        now_ms = int(time.time() * 1000)
        since = now_ms - (limit + 100) * candle_ms  # request a bit extra past the window

    all_rows = []
    current_since = since
    page = min(limit or 1500, 1500)
    if page < 1500:
        # small limits still need full forward pagination so we land the most
        # recent `limit` candles (a single page anchored at `since` returns the
        # OLDEST limit candles inside the window, missing the present).
        page = 1500
    while len(all_rows) < (limit or 1500):
        rows = ex.fetch_ohlcv(symbol, timeframe, since=current_since, limit=page)
        if not rows:
            break
        all_rows.extend(rows)
        last_ts = rows[-1][0]
        current_since = last_ts + 1
        time.sleep(ex.rateLimit / 1000.0)
    if not all_rows:
        raise RuntimeError(f"No OHLCV data returned for {symbol} {timeframe}")
    df = pd.DataFrame(all_rows, columns=["ts", "open", "high", "low", "close", "volume"])
    df["ts"] = pd.to_datetime(df["ts"], unit="ms", utc=True)
    df = df.drop_duplicates(subset="ts").set_index("ts").sort_index()
    df = df.iloc[-limit:]
    if cache:
        df.to_csv(cache_path)
    return df


def _swap_symbol(symbol):
    """Map spot symbol to perpetual swap symbol for funding/OI endpoints."""
    base, quote = symbol.split("/")
    return f"{base}/{quote}:{quote}"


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
