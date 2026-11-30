"""Sector rotation by momentum.

Each month-end, rank the SPDR sector ETFs by their return over the past
``lookback`` months, *skipping* the most recent ``skip`` month(s), and hold
the top ``top_n`` in equal weight until the next month-end.

Why skip a month? Over very short horizons returns tend to reverse rather
than continue, so the classic "12-1" momentum signal leaves out the last month.

Optional absolute-momentum filter: only hold a sector whose own momentum is
positive; its slot goes to cash otherwise. That gives some crash protection.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TICKERS = ["XLK", "XLF", "XLE", "XLV", "XLY", "XLP", "XLI", "XLU", "XLB", "XLRE", "XLC"]


def month_end_dates(index: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The last trading day of each calendar month in ``index``.

    The final month is dropped if it may be incomplete (its last date is
    the last date in the data and not the true month-end).
    """
    s = pd.Series(index, index=index)
    ends = pd.DatetimeIndex(s.groupby(index.to_period("M")).max().values)
    last = ends[-1]
    if (last + pd.offsets.BDay(1)).month == last.month:  # month not finished yet
        ends = ends[:-1]
    return ends


def generate_weights(
    prices: pd.DataFrame,
    lookback: int = 12,
    skip: int = 1,
    top_n: int = 3,
    abs_filter: bool = False,
    tickers: list[str] | None = None,
) -> pd.DataFrame:
    tickers = [t for t in (tickers or TICKERS) if t in prices.columns]
    p = prices[tickers]
    rebal_dates = month_end_dates(p.index)
    monthly = p.loc[rebal_dates]

    # Momentum known at month-end m: price(m - skip) / price(m - lookback) - 1
    mom = monthly.shift(skip) / monthly.shift(lookback) - 1

    weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    for date, row in mom.iterrows():
        row = row.dropna()
        if row.empty:
            continue
        picks = row.nlargest(top_n)
        if abs_filter:
            picks = picks[picks > 0]
        target = pd.Series(0.0, index=prices.columns)
        target[picks.index] = 1.0 / top_n  # empty slots stay in cash
        weights.loc[date] = target
    return weights


PARAM_GRID = {"lookback": [3, 6, 9, 12], "top_n": [1, 2, 3, 4, 5]}
