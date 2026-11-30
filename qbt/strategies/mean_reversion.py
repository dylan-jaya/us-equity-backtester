"""Short-term mean reversion with RSI(2).

Large index ETFs have historically tended to bounce after a few sharp
down days. Rule, per ticker:
    * enter long when RSI(``period``) drops below ``entry``
      (optionally only when price is above its 200-day average: buy dips in
      uptrends, not falling knives),
    * exit when RSI rises above ``exit``.
Each ticker gets an equal slice of capital (1 / number of tickers).

RSI uses Wilder's smoothing: an exponential average with alpha = 1/period.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TICKERS = ["SPY", "QQQ"]


def rsi(prices: pd.Series, period: int = 2) -> pd.Series:
    delta = prices.diff()
    gain = delta.clip(lower=0).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    loss = (-delta.clip(upper=0)).ewm(alpha=1 / period, adjust=False, min_periods=period).mean()
    rs = gain / loss
    out = 100 - 100 / (1 + rs)
    return out.where(loss > 0, 100.0).where(gain.notna())


def generate_weights(
    prices: pd.DataFrame,
    period: int = 2,
    entry: float = 10.0,
    exit: float = 70.0,
    trend_filter: bool = True,
    tickers: list[str] | None = None,
) -> pd.DataFrame:
    tickers = [t for t in (tickers or TICKERS) if t in prices.columns]
    slice_ = 1.0 / len(tickers)
    weights = pd.DataFrame(0.0, index=prices.index, columns=prices.columns)
    for t in tickers:
        p = prices[t]
        r = rsi(p, period)
        enter = r < entry
        if trend_filter:
            enter &= p > p.rolling(200).mean()
        # 1 on entry days, 0 on exit days, otherwise carry the last state.
        state = pd.Series(np.nan, index=p.index)
        state[r > exit] = 0.0
        state[enter] = 1.0
        weights[t] = state.ffill().fillna(0.0) * slice_
    return weights


PARAM_GRID = {"entry": [5, 10, 15, 20, 30], "exit": [50, 60, 70, 80, 90]}
