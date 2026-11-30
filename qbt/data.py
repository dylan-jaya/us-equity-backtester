"""Price data: download adjusted closes from yfinance and cache them locally.

Each ticker's full daily history is cached as one parquet file in ``data/``.
The cache is refreshed when it is more than ``max_age_days`` old, so repeated
backtests don't hit Yahoo every time.
"""

from __future__ import annotations

import time
from pathlib import Path

import pandas as pd
import yfinance as yf

CACHE_DIR = Path(__file__).resolve().parent.parent / "data"


def _cache_path(ticker: str) -> Path:
    return CACHE_DIR / f"{ticker.upper().replace('^', '_')}.parquet"


def _download(tickers: list[str]) -> pd.DataFrame:
    """Download full adjusted-close history for several tickers at once."""
    raw = yf.download(
        tickers,
        period="max",
        auto_adjust=True,  # Close is adjusted for splits and dividends
        progress=False,
        threads=True,
    )
    if raw.empty:
        raise RuntimeError(f"yfinance returned no data for {tickers}")
    close = raw["Close"]
    if isinstance(close, pd.Series):  # single ticker
        close = close.to_frame(tickers[0])
    close.index = pd.to_datetime(close.index).tz_localize(None)
    return close


def load_prices(
    tickers: list[str] | str,
    start: str | None = None,
    end: str | None = None,
    max_age_days: float = 1.0,
) -> pd.DataFrame:
    """Return adjusted daily closes (dates x tickers), using the local cache.

    Columns keep the order of ``tickers``. Dates are the union of all trading
    days; a ticker is NaN before it started trading (e.g. XLRE before 2015).
    Isolated gaps after a ticker's first price are forward-filled.
    """
    if isinstance(tickers, str):
        tickers = [tickers]
    tickers = [t.upper() for t in tickers]
    CACHE_DIR.mkdir(parents=True, exist_ok=True)

    stale = []
    for t in tickers:
        p = _cache_path(t)
        if not p.exists() or (time.time() - p.stat().st_mtime) > max_age_days * 86400:
            stale.append(t)

    if stale:
        fresh = _download(stale)
        for t in stale:
            if t not in fresh.columns or fresh[t].dropna().empty:
                raise RuntimeError(f"No price data for {t}")
            fresh[[t]].dropna().to_parquet(_cache_path(t))

    frames = [pd.read_parquet(_cache_path(t))[t] for t in tickers]
    prices = pd.concat(frames, axis=1).sort_index()

    # Forward-fill gaps (ffill never fills before a series' first price).
    # Never backfill: that would invent prices from the future.
    prices = prices.ffill()

    if start:
        prices = prices.loc[pd.Timestamp(start):]
    if end:
        prices = prices.loc[: pd.Timestamp(end)]
    return prices.dropna(how="all")
