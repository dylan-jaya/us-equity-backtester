import numpy as np
import pandas as pd
import pytest

from qbt import backtest, buy_and_hold

IDX = pd.bdate_range("2020-01-01", periods=10)


def drift_prices(rate=0.001, n=10):
    return pd.DataFrame({"A": 100 * (1 + rate) ** np.arange(n)}, index=IDX[:n])


def test_known_answer_constant_drift():
    prices = drift_prices()
    weights = pd.DataFrame({"A": 1.0}, index=prices.index)
    res = backtest(prices, weights, cost_bps=5, slippage_bps=5)
    # Day 0: no position yet (one-bar lag), pays 10 bps to buy.
    assert res.returns.iloc[0] == pytest.approx(-0.001)
    # Afterwards: earns exactly the drift, no further trading.
    np.testing.assert_allclose(res.returns.iloc[1:], 0.001)
    assert res.turnover.sum() == pytest.approx(1.0)


def test_one_bar_lag():
    prices = drift_prices()
    weights = pd.DataFrame({"A": np.nan}, index=prices.index)
    weights.iloc[3] = 1.0  # signal on day 3
    res = backtest(prices, weights, cost_bps=0, slippage_bps=0)
    assert res.positions["A"].iloc[3] == 0.0   # not yet held on the signal day
    assert res.positions["A"].iloc[4] == 1.0   # held from the next day
    assert res.returns.iloc[3] == 0.0
    assert res.returns.iloc[4] == pytest.approx(0.001)


def test_weights_drift_between_rebalances():
    prices = pd.DataFrame({"A": [100, 110, 110], "B": [100, 100, 100]}, index=IDX[:3], dtype=float)
    weights = pd.DataFrame(np.nan, index=prices.index, columns=prices.columns)
    weights.iloc[0] = [0.5, 0.5]
    res = backtest(prices, weights, cost_bps=0, slippage_bps=0)
    assert res.returns.iloc[1] == pytest.approx(0.05)
    np.testing.assert_allclose(res.positions.iloc[2], [0.55 / 1.05, 0.5 / 1.05])


def test_switching_costs_double_turnover():
    prices = pd.DataFrame({"A": 100.0, "B": 100.0}, index=IDX[:3])
    weights = pd.DataFrame([[1, 0], [0, 1], [0, 1]], index=prices.index, columns=["A", "B"], dtype=float)
    res = backtest(prices, weights, cost_bps=10, slippage_bps=0)
    assert res.turnover.iloc[1] == pytest.approx(2.0)  # sell all A, buy all B
    assert res.costs.iloc[1] == pytest.approx(0.002)


def test_short_position_loses_when_price_rises():
    prices = drift_prices(0.01)
    weights = pd.DataFrame({"A": -1.0}, index=prices.index)
    res = backtest(prices, weights, cost_bps=0, slippage_bps=0)
    assert res.returns.iloc[1] == pytest.approx(-0.01)


def test_weight_on_missing_price_raises():
    prices = pd.DataFrame({"A": [np.nan, 100, 101]}, index=IDX[:3])
    weights = pd.DataFrame({"A": [1.0, 1.0, 1.0]}, index=IDX[:3])
    with pytest.raises(ValueError):
        backtest(prices, weights)


def test_buy_and_hold_matches_price_ratio():
    prices = pd.DataFrame({"SPY": [100, 95, 120, 130]}, index=IDX[:4], dtype=float)
    res = buy_and_hold(prices, "SPY", cost_bps=0, slippage_bps=0)
    assert res.equity.iloc[-1] == pytest.approx(1.30)
