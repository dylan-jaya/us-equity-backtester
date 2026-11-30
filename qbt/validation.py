"""Tools for checking whether a backtest result is real or just curve-fit.

* ``grid_search``: score every parameter combination over a period.
* ``sensitivity``: the same, pivoted into a 2-D table. A robust strategy
  shows a broad plateau of decent results; a fragile one shows a single
  bright cell surrounded by bad ones.
* ``walk_forward``: repeatedly pick the best parameters on a past
  window, then trade them on the *next* window that the choice never saw.
  Stitching those out-of-sample windows together gives a fairer estimate of
  what the "optimize then trade" process would actually have earned.
"""

from __future__ import annotations

from itertools import product
from typing import Callable

import pandas as pd

from . import metrics
from .engine import Result, backtest

METRICS: dict[str, Callable[[pd.Series], float]] = {
    "sharpe": metrics.sharpe,
    "cagr": metrics.cagr,
    "calmar": metrics.calmar,
    "sortino": metrics.sortino,
}


def param_combos(grid: dict[str, list]) -> list[dict]:
    keys = list(grid)
    combos = [dict(zip(keys, values)) for values in product(*grid.values())]
    # Moving-average grids: fast must be shorter than slow.
    return [c for c in combos if not ("fast" in c and "slow" in c and c["fast"] >= c["slow"])]


def _all_weights(prices, strategy_fn, grid, fixed):
    # Strategies are causal (checked by tests), so computing weights over the
    # full history and slicing later doesn't leak future information.
    return [(c, strategy_fn(prices, **fixed, **c)) for c in param_combos(grid)]


def grid_search(
    prices: pd.DataFrame,
    strategy_fn: Callable,
    grid: dict[str, list],
    start=None,
    end=None,
    metric: str = "sharpe",
    fixed: dict | None = None,
    precomputed=None,
    **bt_kwargs,
) -> pd.DataFrame:
    fixed = fixed or {}
    score = METRICS[metric]
    rows = []
    for combo, w in precomputed or _all_weights(prices, strategy_fn, grid, fixed):
        p = prices.loc[start:end]
        res = backtest(p, w.loc[start:end], **bt_kwargs)
        rows.append({**combo, metric: score(res.returns)})
    return pd.DataFrame(rows)


def sensitivity(
    prices, strategy_fn, grid, start=None, end=None, metric="sharpe", fixed=None, **bt_kwargs
) -> pd.DataFrame:
    """2-parameter grid -> table (rows = first param, columns = second)."""
    if len(grid) != 2:
        raise ValueError("sensitivity needs exactly two parameters")
    p1, p2 = list(grid)
    df = grid_search(prices, strategy_fn, grid, start, end, metric, fixed, **bt_kwargs)
    return df.pivot(index=p1, columns=p2, values=metric)


def walk_forward(
    prices: pd.DataFrame,
    strategy_fn: Callable,
    grid: dict[str, list],
    train_years: int = 5,
    test_years: int = 1,
    metric: str = "sharpe",
    fixed: dict | None = None,
    **bt_kwargs,
) -> tuple[Result, pd.DataFrame]:
    """Rolling optimize-then-trade. Returns (out-of-sample Result, chosen params)."""
    fixed = fixed or {}
    precomputed = _all_weights(prices, strategy_fn, grid, fixed)
    first, last = prices.index[0], prices.index[-1]

    chosen, pieces = [], []
    train_start = first
    while True:
        train_end = train_start + pd.DateOffset(years=train_years)
        test_end = train_end + pd.DateOffset(years=test_years)
        if train_end >= last:
            break
        scores = grid_search(
            prices, strategy_fn, grid, train_start, train_end - pd.Timedelta(days=1),
            metric, fixed, precomputed, **bt_kwargs,
        )
        best_i = scores[metric].idxmax()
        best_combo, best_w = precomputed[best_i]
        test_slice = best_w.loc[train_end : test_end - pd.Timedelta(days=1)]
        pieces.append(test_slice)
        chosen.append({
            "train": f"{train_start:%Y-%m}–{(train_end - pd.Timedelta(days=1)):%Y-%m}",
            "test": f"{train_end:%Y-%m}–{min(test_end - pd.Timedelta(days=1), last):%Y-%m}",
            **best_combo,
            f"train {metric}": scores.loc[best_i, metric],
        })
        train_start = train_start + pd.DateOffset(years=test_years)

    if not pieces:
        raise ValueError("Not enough history for one walk-forward window")
    oos_weights = pd.concat(pieces)
    oos_prices = prices.loc[oos_weights.index[0] : oos_weights.index[-1]]
    result = backtest(oos_prices, oos_weights, name="Walk-forward (out-of-sample)", **bt_kwargs)

    table = pd.DataFrame(chosen)
    # Out-of-sample score of each chosen window, for comparison with its train score.
    table[f"test {metric}"] = [
        METRICS[metric](result.returns.loc[p.index[0] : p.index[-1]]) for p in pieces
    ]
    return result, table
