"""Performance metrics computed from daily returns.

All annualized figures assume 252 trading days a year. Sharpe and Sortino
use a 0% risk-free rate, which flatters cash-heavy strategies slightly in
years when T-bills paid 4-5%.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from .engine import Result

DAYS = 252


def cagr(returns: pd.Series) -> float:
    """Compound annual growth rate."""
    if len(returns) == 0:
        return float("nan")
    total = (1 + returns).prod()
    years = len(returns) / DAYS
    return total ** (1 / years) - 1 if total > 0 else -1.0


def volatility(returns: pd.Series) -> float:
    return returns.std() * np.sqrt(DAYS)


def sharpe(returns: pd.Series) -> float:
    sd = returns.std()
    return returns.mean() / sd * np.sqrt(DAYS) if sd > 0 else float("nan")


def sortino(returns: pd.Series) -> float:
    """Like Sharpe, but only penalizes downside volatility."""
    downside = np.sqrt((np.minimum(returns, 0) ** 2).mean())
    return returns.mean() / downside * np.sqrt(DAYS) if downside > 0 else float("nan")


def drawdown(returns: pd.Series) -> pd.Series:
    """Percentage below the running peak of the equity curve (<= 0)."""
    equity = (1 + returns).cumprod()
    return equity / equity.cummax() - 1


def max_drawdown(returns: pd.Series) -> float:
    return drawdown(returns).min() if len(returns) else float("nan")


def max_drawdown_days(returns: pd.Series) -> int:
    """Longest stretch (in trading days) spent below a previous peak."""
    underwater = (drawdown(returns) < 0).to_numpy()
    longest = run = 0
    for u in underwater:
        run = run + 1 if u else 0
        longest = max(longest, run)
    return longest


def calmar(returns: pd.Series) -> float:
    mdd = max_drawdown(returns)
    return cagr(returns) / abs(mdd) if mdd < 0 else float("nan")


def hit_rate(returns: pd.Series) -> float:
    """Share of days with a non-zero return that were positive."""
    active = returns[returns != 0]
    return (active > 0).mean() if len(active) else float("nan")


def summary(result: Result) -> dict[str, float]:
    r = result.returns
    years = len(r) / DAYS
    return {
        "CAGR": cagr(r),
        "Volatility": volatility(r),
        "Sharpe": sharpe(r),
        "Sortino": sortino(r),
        "Max drawdown": max_drawdown(r),
        "Longest drawdown (days)": max_drawdown_days(r),
        "Calmar": calmar(r),
        "Hit rate": hit_rate(r),
        "Turnover / year": result.turnover.sum() / years if years else float("nan"),
        "Costs / year": result.costs.sum() / years if years else float("nan"),
        "Avg exposure": result.exposure.mean(),
    }


PERCENT_METRICS = {"CAGR", "Volatility", "Max drawdown", "Hit rate", "Costs / year", "Avg exposure"}


def format_metric(name: str, value: float) -> str:
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return "–"
    if name in PERCENT_METRICS:
        return f"{value:.1%}" if name != "Costs / year" else f"{value:.2%}"
    if name == "Longest drawdown (days)":
        return f"{int(value):,}"
    if name == "Turnover / year":
        return f"{value:.1f}×"
    return f"{value:.2f}"
