"""The backtest engine.

Strategies only say *what they want to hold* (target weights). The engine
decides *when* that happens and what it costs, so a strategy can't
accidentally trade on information it didn't have yet.

Timing rule (the one-bar lag):
    A target weight on date t is computed from prices up to the close of t.
    The trade happens at the close of t, so the new position earns returns
    from t+1 onwards. Day t's return is earned by the position held *before*
    the rebalance.

Weights:
    * A row of numbers is a rebalance to those weights.
    * A row of all-NaN means "no trade today": positions drift with prices.
    * Whatever isn't invested (1 - sum of weights) is cash earning 0%.
      Negative weights are shorts.

Costs:
    turnover_t = sum(|new weight - drifted weight|), charged at
    (cost_bps + slippage_bps) per unit of turnover, on the day of the trade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd


@dataclass
class Result:
    returns: pd.Series          # net daily returns (after costs)
    gross_returns: pd.Series    # daily returns before costs
    costs: pd.Series            # daily cost as a fraction of equity
    turnover: pd.Series         # daily turnover (sum of |weight changes|)
    positions: pd.DataFrame     # weights held during each day (start of day)
    name: str = "strategy"

    @property
    def equity(self) -> pd.Series:
        return (1 + self.returns).cumprod()

    @property
    def exposure(self) -> pd.Series:
        """Gross exposure: sum of |weights| held each day."""
        return self.positions.abs().sum(axis=1)

    def slice(self, start=None, end=None) -> "Result":
        s = slice(start, end)
        return Result(
            self.returns.loc[s], self.gross_returns.loc[s], self.costs.loc[s],
            self.turnover.loc[s], self.positions.loc[s], self.name,
        )


def backtest(
    prices: pd.DataFrame,
    weights: pd.DataFrame,
    cost_bps: float = 5.0,
    slippage_bps: float = 5.0,
    name: str = "strategy",
) -> Result:
    """Simulate holding ``weights`` over ``prices``. See module docstring."""
    if isinstance(prices, pd.Series):
        prices = prices.to_frame()
    if isinstance(weights, pd.Series):
        weights = weights.to_frame(prices.columns[0])

    weights = weights.reindex(index=prices.index, columns=prices.columns)
    rebalance = weights.notna().any(axis=1).to_numpy()
    w_target = weights.fillna(0.0).to_numpy()

    # You can't hold something that has no price yet.
    no_price = prices.isna().to_numpy()
    if np.any(rebalance[:, None] & no_price & (w_target != 0)):
        bad = weights.where(prices.isna() & (weights.fillna(0) != 0)).stack()
        raise ValueError(f"Target weight on an asset with no price, e.g. {bad.index[0]}")

    rets = prices.pct_change(fill_method=None).fillna(0.0).to_numpy()
    cost_rate = (cost_bps + slippage_bps) / 1e4

    n, k = rets.shape
    held = np.zeros(k)                  # weights at the start of the day
    positions = np.zeros((n, k))
    gross = np.zeros(n)
    turnover = np.zeros(n)

    for i in range(n):
        positions[i] = held
        port_ret = held @ rets[i]
        gross[i] = port_ret
        # Let today's price moves drift the weights.
        if port_ret > -1:
            held = held * (1 + rets[i]) / (1 + port_ret)
        # Trade at the close if the strategy asked to.
        if rebalance[i]:
            turnover[i] = np.abs(w_target[i] - held).sum()
            held = w_target[i].copy()

    costs = turnover * cost_rate
    idx = prices.index
    return Result(
        returns=pd.Series(gross - costs, idx, name=name),
        gross_returns=pd.Series(gross, idx, name=name),
        costs=pd.Series(costs, idx, name=name),
        turnover=pd.Series(turnover, idx, name=name),
        positions=pd.DataFrame(positions, idx, prices.columns),
        name=name,
    )


def buy_and_hold(prices: pd.DataFrame, ticker: str, **kwargs) -> Result:
    """Benchmark: put 100% into one ticker on the first day and hold."""
    p = prices[[ticker]].dropna()
    w = pd.DataFrame(np.nan, index=p.index, columns=[ticker])
    w.iloc[0] = 1.0
    return backtest(p, w, name=f"{ticker} buy & hold", **kwargs)
