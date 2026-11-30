"""qbt: a small, honest vectorized backtester."""

from .data import load_prices
from .engine import Result, backtest, buy_and_hold
from . import metrics

__all__ = ["load_prices", "Result", "backtest", "buy_and_hold", "metrics"]
