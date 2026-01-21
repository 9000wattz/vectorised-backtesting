from __future__ import annotations

import numpy as np
import pandas as pd

from vectorised_backtesting.signals.sma import sma_crossover


def test_sma_crossover_emits_nan_until_warmup() -> None:
    index = pd.date_range("2021-01-01", periods=5, freq="D")
    prices = pd.Series([1, 2, 3, 4, 5], index=index)

    signal = sma_crossover(prices, fast=2, slow=3, long_only=False)

    assert signal.iloc[0:2].isna().all()
    expected = pd.Series([np.nan, np.nan, 1.0, 1.0, 1.0], index=index, name="target_position")
    assert np.allclose(signal.iloc[2:].values, expected.iloc[2:].values)
