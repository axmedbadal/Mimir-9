"""Real-market-data fetcher pagination and cache-key tests (no network)."""

import numpy as np
import pandas as pd
import pytest

import data.fetcher as fetcher
from config import settings


class _FakeExchange:
    rateLimit = 0

    def __init__(self, bars=None):
        self.calls = []
        self.bars = bars

    def fetch_ohlcv(self, symbol, timeframe, since=None, limit=None):
        self.calls.append({"symbol": symbol, "timeframe": timeframe,
                           "since": since, "limit": limit})
        n = int(limit)
        start = int(since)
        step = 300_000 if timeframe == "5m" else 86_400_000
        close = 100.0 + len(self.calls)
        return [
            [start + j * step, close - 1.0, close + 1.0, close - 2.0,
             close, 1000.0]
            for j in range(n)
        ]


def test_fetch_ohlcv_pages_at_most_1000_and_returns_requested_limit(
        tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path))
    ex = _FakeExchange()
    monkeypatch.setattr(fetcher, "_new_exchange", lambda: ex)
    df = fetcher.fetch_ohlcv("SOL/USDT", "5m", limit=1500, cache=False)
    assert len(df) == 1500
    assert len(ex.calls) == 2
    assert all(c["limit"] <= 1000 for c in ex.calls)
    assert ex.calls[0]["limit"] == 1000


def test_fetch_ohlcv_explicit_since_is_part_of_cache_key(
        tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "DATA_DIR", str(tmp_path))
    ex = _FakeExchange()
    monkeypatch.setattr(fetcher, "_new_exchange", lambda: ex)

    first = fetcher.fetch_ohlcv("SOL/USDT", "5m", limit=100,
                                since=1_700_000_000_000, cache=True)
    assert len(ex.calls) == 1
    cache1 = tmp_path / "SOL_USDT_5m_100_since1700000000000.csv"
    assert cache1.exists()

    # Same explicit since -> fresh cache hit, no exchange request.
    again = fetcher.fetch_ohlcv("SOL/USDT", "5m", limit=100,
                                since=1_700_000_000_000, cache=True)
    assert len(ex.calls) == 1
    assert again.equals(first)

    # Different explicit since must not reuse the first window's cache.
    second = fetcher.fetch_ohlcv("SOL/USDT", "5m", limit=100,
                                 since=1_700_100_000_000, cache=True)
    assert len(ex.calls) == 2
    cache2 = tmp_path / "SOL_USDT_5m_100_since1700100000000.csv"
    assert cache2.exists()
    assert not second.equals(first)
