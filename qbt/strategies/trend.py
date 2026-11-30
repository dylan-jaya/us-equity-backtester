"""Trend following on a single index: be invested when the trend is up.

Rule: hold 100% of ``ticker`` while its fast moving average is above its slow
moving average, otherwise sit in cash. With ``fast=1`` this is the classic
"price above the 200-day average" filter.

The idea: big drawdowns tend to happen in downtrends, so stepping aside can
cut the worst losses, at the price of lagging on sharp rebounds.
"""

from __future__ import annotations

import pandas as pd

TICKERS = ["SPY"]


def generate_weights(
    prices: pd.DataFrame, ticker: str = "SPY", fast: int = 50, slow: int = 200
) -> pd.DataFrame:
    if fast >= slow:
        raise ValueError("fast must be shorter than slow")
    p = prices[ticker]
    fast_ma = p.rolling(fast).mean()
    slow_ma = p.rolling(slow).mean()
    invested = (fast_ma > slow_ma).astype(float)
    invested[slow_ma.isna()] = 0.0  # not enough history yet
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    weights[ticker] = invested
    return weights


PARAM_GRID = {"fast": [1, 10, 20, 50, 100], "slow": [100, 150, 200, 250]}
