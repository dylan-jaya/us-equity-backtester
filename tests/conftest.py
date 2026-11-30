import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from qbt.strategies import mean_reversion, momentum  # noqa: E402

COLUMNS = momentum.TICKERS + mean_reversion.TICKERS + ["KO", "PEP"]


@pytest.fixture
def random_prices() -> pd.DataFrame:
    """Reproducible random-walk prices for every ticker the strategies use."""
    rng = np.random.default_rng(42)
    idx = pd.bdate_range("2010-01-01", periods=1500)
    rets = rng.normal(0.0004, 0.012, size=(len(idx), len(COLUMNS)))
    prices = pd.DataFrame(100 * np.exp(np.cumsum(rets, axis=0)), index=idx, columns=COLUMNS)
    prices.loc[: idx[300], "XLC"] = np.nan  # a ticker that lists later
    return prices
