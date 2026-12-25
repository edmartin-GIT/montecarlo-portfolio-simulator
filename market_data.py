"""Daily prices from Yahoo Finance, cached so repeat visits don't hit Yahoo again."""

import threading
import time
from datetime import datetime, timedelta

import pandas as pd
import yfinance as yf

CACHE_SECONDS = 3600
CACHE_ENTRIES = 200

_cache = {}
_lock = threading.Lock()  # yfinance.download keeps shared state between calls


def get_prices(tickers, years):
    key = (tuple(sorted(set(tickers))), years)
    with _lock:
        hit = _cache.get(key)
        if hit and time.monotonic() - hit[0] < CACHE_SECONDS:
            return hit[1]
        end = datetime.now()
        data = yf.download(
            list(key[0]), start=end - timedelta(days=years * 365), end=end,
            auto_adjust=True, progress=False, timeout=15,
        )
        if data is None or data.empty:
            return pd.DataFrame()
        prices = data["Close"]
        if isinstance(prices, pd.Series):
            prices = prices.to_frame(name=key[0][0])
        prices = prices.dropna(axis=1, how="all")
        if set(key[0]) <= set(prices.columns):  # don't remember partial failures
            _cache.pop(key, None)
            _cache[key] = (time.monotonic(), prices)
            while len(_cache) > CACHE_ENTRIES:
                _cache.pop(next(iter(_cache)))
        return prices
