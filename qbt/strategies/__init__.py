"""Strategies.

Every strategy is a function ``generate_weights(prices, **params)`` that
returns target weights (dates x tickers). It may only use prices up to and
including each date; ``tests/test_lookahead.py`` checks that for all of them.
"""

from . import mean_reversion, momentum, pairs, trend

__all__ = ["trend", "momentum", "mean_reversion", "pairs"]
