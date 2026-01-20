# Vector BT

Minimal vectorised backtester with explicit execution lag, trade-based costs, and a compact results object. Supports single asset position backtests and multi asset weight backtests.

## Assumptions and limitations
- Single asset positions and multi asset weights only.
- No share accounting, cash, borrow/financing, corporate actions, intrabar simulation, partial fills, or advanced market impact.
- Costs are applied only on trades (changes in holdings), not every bar.
- Returns are simple percentage returns from prices.

## Public API
```python
from vector_bt import backtest_positions, backtest_weights

# Single asset positions
result = backtest_positions(
    prices: pandas.Series | pandas.DataFrame,
    target_position: pandas.Series | pandas.DataFrame,
    lag: int = 1,
    cost_model: CostModel | None = None,
)

# Multi asset weights
result = backtest_weights(
    prices: pandas.DataFrame,
    target_weights: pandas.DataFrame,
    lag: int = 1,
    cost_model: CostModel | None = None,
    constraints: WeightConstraints | None = None,
)
```

Rules:
- `prices` and `target_position` must align on index for position backtests.
- `prices` and `target_weights` must align on both index and columns for weight backtests.
- `lag` must be >= 0. `lag=0` is allowed but can introduce lookahead if targets are not lag-safe.
- Inputs accept Series or single-column DataFrame for positions; weights require DataFrames. Internally all math is 2D `(t, n)` arrays.

## Examples (notebook)
```bash
jupyter notebook examples/multi_asset_demo.ipynb
```

## Lag and lookahead
Execution lag shifts target positions/weights forward by `lag` bars:
- `holdings[t] = target_position[t - lag]`
- `held_weights[t] = target_weights[t - lag]`
- With `lag=1`, today’s target applies tomorrow, avoiding using today’s information.
- With `lag=0`, you can accidentally use same-bar information; use with care.

## Cost modelling
Two simple models are included:
- `FixedBpsCost`: applies costs based on trade notional and converts to return space by dividing by the (gross) equity curve.
- `FixedBpsOnTurnoverCost`: applies costs based on weight turnover per bar: `bps / 1e4 * sum(abs(trades))`.

Both are designed to be easy to replace with more detailed models later.

## Constraints
`WeightConstraints` applies basic row-wise limits for weight backtests, in this order:
1. Clip elementwise by `max_abs_weight` if set.
2. Shift rows to match `net_target` if set.
3. Rescale rows to enforce `gross_limit` if set.

## Outputs
`BacktestResult` supports both workflows:
- Asset-level fields are Series for single asset and DataFrames for multi asset.
- Portfolio-level fields (`gross_returns`, `net_returns`, `equity`, `turnover`) are Series for both.
- `to_frame()` returns a portfolio-level view for quick inspection.
- `trade_log()` returns one row per trade event (and per asset for multi asset).

## Tests
```bash
pytest
```
