import numpy as np
import pandas as pd
import pytest

from qbt import metrics


def test_cagr_of_constant_daily_return():
    r = pd.Series([0.001] * 252)
    assert metrics.cagr(r) == pytest.approx(1.001 ** 252 - 1)


def test_max_drawdown_and_duration():
    # equity: 1, 1.1, 0.88, 0.99, 1.21 -> peak 1.1, trough 0.88 = -20%
    r = pd.Series([0.0, 0.1, -0.2, 0.125, 0.2222222])
    assert metrics.max_drawdown(r) == pytest.approx(-0.2)
    assert metrics.max_drawdown_days(r) == 2


def test_sharpe_scales_with_sqrt_time():
    rng = np.random.default_rng(0)
    r = pd.Series(rng.normal(0.001, 0.01, 10_000))
    assert metrics.sharpe(r) == pytest.approx(r.mean() / r.std() * np.sqrt(252))


def test_hit_rate_ignores_flat_days():
    r = pd.Series([0.01, -0.01, 0.0, 0.0, 0.02])
    assert metrics.hit_rate(r) == pytest.approx(2 / 3)
