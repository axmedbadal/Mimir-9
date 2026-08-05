"""Phase 11: fetch 5m (execution) + 1d (alpha) for SOL/XRP/ADA/XLM. Caches to CSV."""
import sys
import os.path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import settings
from data import fetcher

if __name__ == "__main__":
    for s in settings.SYMBOLS:
        d = fetcher.load_multi_timeframe(s, cache=True)
        df = d["df"]
        macro = d["macro"]
        print(f"{s}: {len(df):,} 5m {df.index[0]} -> {df.index[-1]} | "
              f"1d {len(macro):,} {macro.index[0]} -> {macro.index[-1]}")
