"""Pairs trading with cointegration.

Two prices are *cointegrated* when some combination of them,
    spread = log(A) - beta * log(B),
tends to return to its average even though A and B wander on their own.
When the spread is unusually wide, bet on it closing:
    * z-score < -entry: long the spread  (buy A, short beta x B)
    * z-score > +entry: short the spread (sell A, buy beta x B)
    * |z-score| < exit: close the position.

The z-score uses a rolling mean and standard deviation of the spread, so it
only ever looks backwards. The pair and ``beta`` must be chosen on a training
period (``find_pairs``) and then traded *after* it. Choosing them on the
whole history is a classic source of fake backtest profits.

Weights are scaled so the two legs' gross exposure sums to 1.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.tsa.stattools import coint

# Pairs that have an economic reason to move together.
CANDIDATES = [
    ("KO", "PEP"), ("XOM", "CVX"), ("GLD", "GDX"), ("EWA", "EWC"),
    ("V", "MA"), ("HD", "LOW"), ("UPS", "FDX"), ("MCD", "YUM"),
]
TICKERS = sorted({t for pair in CANDIDATES for t in pair})


def hedge_ratio(a: pd.Series, b: pd.Series) -> float:
    """OLS slope of log(A) on log(B)."""
    x = sm.add_constant(np.log(b))
    return float(sm.OLS(np.log(a), x).fit().params.iloc[1])


def find_pairs(train_prices: pd.DataFrame, candidates=None) -> pd.DataFrame:
    """Engle-Granger cointegration test on each candidate pair (training data only).

    Returns pairs sorted by p-value (lower = stronger evidence of cointegration).
    """
    if candidates is None:
        candidates = CANDIDATES
    elif candidates == "all":
        candidates = list(combinations(train_prices.columns, 2))
    rows = []
    for a, b in candidates:
        if a not in train_prices or b not in train_prices:
            continue
        df = train_prices[[a, b]].dropna()
        if len(df) < 250:
            continue
        _, pvalue, _ = coint(np.log(df[a]), np.log(df[b]))
        rows.append({"a": a, "b": b, "pvalue": pvalue, "beta": hedge_ratio(df[a], df[b])})
    return pd.DataFrame(rows).sort_values("pvalue").reset_index(drop=True)


def generate_weights(
    prices: pd.DataFrame,
    a: str,
    b: str,
    beta: float,
    window: int = 60,
    entry: float = 2.0,
    exit: float = 0.5,
) -> pd.DataFrame:
    spread = np.log(prices[a]) - beta * np.log(prices[b])
    z = (spread - spread.rolling(window).mean()) / spread.rolling(window).std()

    # +1 = long spread, -1 = short spread, 0 = flat; NaN = keep previous state.
    state = pd.Series(np.nan, index=prices.index)
    state[z.abs() < exit] = 0.0
    state[z < -entry] = 1.0
    state[z > entry] = -1.0
    state = state.ffill().fillna(0.0)

    gross = 1 + abs(beta)
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    weights[a] = state / gross
    weights[b] = -state * beta / gross
    return weights


PARAM_GRID = {"entry": [1.0, 1.5, 2.0, 2.5, 3.0], "window": [20, 40, 60, 120]}
