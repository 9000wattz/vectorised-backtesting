# Vector BT

Minimal vectorised backtester with explicit execution lag, trade-based costs, and a compact results object. Supports single asset positions, multi asset weights, execution aware trade and cash accounting, and a constrained optimiser.

## Assumptions and limitations
- Single asset positions and multi asset weights are supported.
- Trade and cash accounting is execution aware and share based, with simple commission and spread models.
- No share based borrow limits, cash constraints, corporate actions, intrabar simulation, partial fills, or advanced market impact.
- Returns are simple percentage returns from prices.

## Public API
```python
from vector_bt import (
    backtest_positions,
    backtest_weights,
    backtest_weights_with_cash_accounting,
    estimate_cov,
    estimate_mu,
    mean_variance_weights,
    minimum_variance_weights,
)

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

# Multi asset trade and cash accounting
result = backtest_weights_with_cash_accounting(
    prices: pandas.DataFrame,
    target_weights: pandas.DataFrame,
    lag: int = 1,
    constraints: WeightConstraints | None = None,
    execution: ExecutionConfig | None = None,
    trade_cost_model: TradeCostModel | None = None,
    financing: FinancingConfig | None = None,
)
```

Rules:
- `prices` and `target_position` must align on index for position backtests.
- `prices` and `target_weights` must align on both index and columns for weight and cash accounting backtests.
- `lag` must be >= 0. `lag=0` is allowed but can introduce lookahead if targets are not lag-safe.
- Inputs accept Series or single-column DataFrame for positions; weights require DataFrames. Internally all math is 2D `(t, n)` arrays.

## Optimiser (analytic closed form)
The optimiser module provides analytic solvers for full investment portfolios using closed form solutions. It focuses on mean variance and minimum variance problems, applies ridge conditioning, and returns diagnostics for symmetry, positive semidefinite checks, and condition numbers.

Limitations:
- Unconstrained, full investment only (no box, group, factor, or turnover constraints).

Example:
```python
from vector_bt import backtest_weights, estimate_cov, estimate_mu, mean_variance_weights
from vector_bt.optim.estimators import returns_from_prices

returns = returns_from_prices(prices)
mu = estimate_mu(returns, ew_span=60)
cov = estimate_cov(returns, ew_span=60)
optim_result = mean_variance_weights(mu, cov, risk_aversion=2.0, net_target=1.0)

target_weights = pd.DataFrame(
    [optim_result.weights.values] * len(prices.index),
    index=prices.index,
    columns=prices.columns,
)
result = backtest_weights(prices, target_weights, lag=1)
```

## Examples (notebooks)
```bash
jupyter notebook examples/single_asset_positions_demo.ipynb
jupyter notebook examples/multi_asset_weights_demo.ipynb
jupyter notebook examples/multi_asset_cash_accounting_execution_demo.ipynb
jupyter notebook examples/optimiser_constrained_mean_variance_with_exposure_and_group_limits_demo.ipynb
jupyter notebook examples/optimiser_analytic_mean_variance_to_backtest_demo.ipynb
```

## Lag and lookahead
Execution lag shifts target positions/weights forward by `lag` bars:
- `holdings[t] = target_position[t - lag]`
- `held_weights[t] = target_weights[t - lag]`
- With `lag=1`, today’s target applies tomorrow, avoiding using today’s information.
- With `lag=0`, you can accidentally use same-bar information; use with care.

## Cost modelling
Two simple models are included for weight space backtests:
- `FixedBpsCost`: applies costs based on trade notional and converts to return space by dividing by the (gross) equity curve.
- `FixedBpsOnTurnoverCost`: applies costs based on weight turnover per bar: `bps / 1e4 * sum(abs(trades))`.

Trade and cash accounting uses cash-based costs applied at trade time:
- `CommissionPerShareCost`: `abs(trade_shares) * commission_per_share`
- `HalfSpreadBpsCost`: `abs(trade_shares) * execution_price * half_spread_bps / 1e4`
- `CompositeTradeCostModel`: sums multiple components

## Execution and financing
Cash accounting is execution aware and share based:
- Target weights are converted to target shares using execution prices at each rebalance.
- Trades update cash and shares, and equity is marked to market each bar.
- `ExecutionConfig` can provide a separate execution price DataFrame for next-open style execution.
- `FinancingConfig` optionally applies cash interest and borrow costs per bar.


## Constrained optimiser
The constrained optimiser solves a mean variance objective with a cvxpy backend and returns auditable diagnostics. It uses a convex solver, reports slack summaries, and surfaces feasibility via solver status; duals are not exposed yet.

Install the optional dependency:
```bash
pip install ".[optim]"
```

Example usage:
```python
from vector_bt import OptimisationConstraints, solve_mean_variance

constraints = OptimisationConstraints(
    max_abs_weight=0.2,
    gross_limit=1.0,
)

result = solve_mean_variance(mu, cov, constraints=constraints, net_target=0.0)
weights = result.weights
```

Constraints supported:
- Budget: sum(weights) == net_target
- Box: min_weight/max_weight and max_abs_weight
- Gross exposure limit
- Group gross and net limits
- Exposure targets with tolerances

Limitations:
- No turnover penalties, transaction cost objectives, factor risk models, or robust optimisation.

## Constraints
`WeightConstraints` applies basic row-wise limits for weight backtests, in this order:
1. Clip elementwise by `max_abs_weight` if set.
2. Shift rows to match `net_target` if set.
3. Rescale rows to enforce `gross_limit` if set.

## Outputs
`BacktestResult` supports all workflows:
- Asset-level fields are Series for single asset and DataFrames for multi asset.
- Portfolio-level fields (`gross_returns`, `net_returns`, `equity`, `turnover`) are Series for all modes.
- Cash accounting additionally includes shares, cash, execution prices, trade shares, trade notional, and cash costs.
- `to_frame()` returns a portfolio-level view for quick inspection.
- `trade_log()` returns one row per trade event (and per asset for multi asset).

## Tests
```bash
pytest
```
