from qbt.strategies import momentum, trend
from qbt.validation import param_combos, sensitivity, walk_forward


def test_param_combos_skip_invalid_ma_pairs():
    combos = param_combos({"fast": [50, 200], "slow": [100, 200]})
    assert {"fast": 200, "slow": 200} not in combos
    assert {"fast": 200, "slow": 100} not in combos
    assert {"fast": 50, "slow": 100} in combos


def test_walk_forward_only_trades_after_first_train_window(random_prices):
    grid = {"lookback": [3, 6], "top_n": [1, 3]}
    res, table = walk_forward(random_prices, momentum.generate_weights, grid, train_years=2, test_years=1)
    assert res.returns.index[0] >= random_prices.index[0].replace(year=random_prices.index[0].year + 2)
    assert set(table["lookback"]) <= {3, 6}
    assert len(table) >= 3


def test_sensitivity_table_shape(random_prices):
    grid = {"fast": [10, 20], "slow": [50, 100, 150]}
    table = sensitivity(random_prices[["SPY"]], trend.generate_weights, grid)
    assert table.shape == (2, 3)
