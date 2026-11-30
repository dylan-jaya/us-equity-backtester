"""A strategy must not use future prices.

Test: change every price *after* date t. If any weight on or before t
changes, the strategy peeked at the future.
"""

import numpy as np
import pandas as pd
import pytest

from qbt.strategies import mean_reversion, momentum, pairs, trend

STRATEGIES = {
    "trend": lambda p: trend.generate_weights(p, fast=20, slow=100),
    "trend_price_filter": lambda p: trend.generate_weights(p, fast=1, slow=200),
    "momentum": lambda p: momentum.generate_weights(p, lookback=6, top_n=3),
    "momentum_abs": lambda p: momentum.generate_weights(p, lookback=12, top_n=2, abs_filter=True),
    "mean_reversion": lambda p: mean_reversion.generate_weights(p, entry=15, exit=70),
    "pairs": lambda p: pairs.generate_weights(p, a="KO", b="PEP", beta=0.9, window=40, entry=1.5),
}


def assert_no_lookahead(fn, prices, cuts=(400, 777, 1100, 1300)):
    base = fn(prices)
    rng = np.random.default_rng(7)
    for cut in cuts:
        t = prices.index[cut]
        shocked = prices.copy()
        future = shocked.index > t
        shocked.loc[future] *= rng.uniform(0.5, 1.5, size=(future.sum(), shocked.shape[1]))
        pd.testing.assert_frame_equal(base.loc[:t], fn(shocked).loc[:t], obj=f"weights up to {t:%Y-%m-%d}")
        # Truncating the data at t must give the same weights too.
        pd.testing.assert_frame_equal(base.loc[:t], fn(prices.loc[:t]), obj=f"truncated at {t:%Y-%m-%d}")


@pytest.mark.parametrize("name", STRATEGIES)
def test_no_lookahead(name, random_prices):
    assert_no_lookahead(STRATEGIES[name], random_prices)


@pytest.mark.parametrize("name", STRATEGIES)
def test_weights_shape_and_sanity(name, random_prices):
    w = STRATEGIES[name](random_prices)
    assert w.index.equals(random_prices.index)
    gross = w.abs().sum(axis=1).dropna()
    assert (gross <= 1 + 1e-9).all(), "strategy uses leverage"
    # Never allocate to a ticker before it has a price.
    assert (w.fillna(0)[random_prices.isna()] .fillna(0) == 0).all().all()


def test_detector_catches_a_cheating_strategy(random_prices):
    """Sanity check on the test itself: a strategy that peeks one day ahead must be caught."""
    def cheat(p):
        tomorrow_up = (p["SPY"].shift(-1) > p["SPY"]).astype(float)
        return pd.DataFrame({"SPY": tomorrow_up}, index=p.index)

    with pytest.raises(AssertionError):
        assert_no_lookahead(cheat, random_prices)
