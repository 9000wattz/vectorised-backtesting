from __future__ import annotations

import numpy as np

from vectorised_backtesting.sim.returns import compute_simple_returns


def test_compute_simple_returns_preserves_shape_for_multi_asset() -> None:
    prices = np.array([[100.0, 50.0], [101.0, 49.0], [102.0, 51.0]])
    returns = compute_simple_returns(prices)

    assert returns.shape == prices.shape
    assert returns[0].tolist() == [0.0, 0.0]
