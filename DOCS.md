# Documentation

## Table of contents
- [Installation and optional extras](#installation-and-optional-extras)
- [Backtesting modes overview](#backtesting-modes-overview)
- [Execution and timing model](#execution-and-timing-model)
- [Cost models and units](#cost-models-and-units)
- [Configuration objects reference](#configuration-objects-reference)
- [API reference](#api-reference)
- [Results object reference](#results-object-reference)
- [Optimiser reference](#optimiser-reference)
- [Examples notebook map](#examples-notebook-map)
- [Troubleshooting](#troubleshooting)
- [API stability and deprecation policy](#api-stability-and-deprecation-policy)
- [Roadmap](#roadmap)

## Installation and optional extras
Basic install:
```bash
pip install -e .
```

Base install includes numpy and pandas. Constrained optimisation requires the optim extra:
```bash
pip install "vectorised-backtesting[optim]"
```

The optim extra installs cvxpy. Analytic solvers work without it.

## Backtesting modes overview
Vectorised Backtesting provides three backtesting modes:
- **Single asset positions**: target positions in return space with an execution lag.
- **Multi asset weights**: target weights in return space with turnover based costs.
- **Trade and cash accounting**: execution aware, share based accounting with cash, financing, and trade costs.

## Execution and timing model

### Global timeline convention
All modes share the same bar timeline. Index `t` refers to the close of bar `t`, and the return labeled `t` is earned over the interval from the close of bar `t-1` to the close of bar `t`.

| Item | Definition |
| --- | --- |
| `returns[t]` | `prices[t] / prices[t-1] - 1` for the interval `(t-1, t)` |
| `holdings[t]` or `held_weights[t]` | position held over the interval `(t-1, t)` |
| `trades[t]` | change in position applied at the close of `t-1` to set `holdings[t]` |
| costs at `t` | applied to trades executed at the close of `t-1` |
| lag `L` | a signal at index `s` becomes tradable at index `s + L + 1` |

This convention removes lookahead: a signal observed at the close of `t` cannot influence `returns[t]`.
Prices must be positive in all backtest modes. When a denominator is zero (for example equity is zero), outputs at that timestamp are NaN rather than silently substituted.

### Single asset positions
1. Compute returns: `returns[t] = prices[t] / prices[t-1] - 1`, with `returns[0] = 0`.
2. Apply lag with the global convention: `holdings[t] = target_position[t - (lag + 1)]`. Early bars are NaN until lagged values exist.
3. Compute trades from changes in holdings, treating NaNs as zero for trade detection.
4. Compute gross returns: `gross_returns[t] = holdings[t] * returns[t]`.
5. Apply return space costs on trades if a cost model is provided.
6. Compute net returns and equity as cumulative products of `1 + net_returns`. Gross equity is computed from `gross_returns`.

### Multi asset weights
1. Compute asset returns from prices, first bar zero.
2. Apply constraints to target weights, then apply lag: `held_weights[t] = target_weights[t - (lag + 1)]`. Early bars are NaN until lagged values exist.
3. Compute trades as changes in held weights, treating NaNs as zero for trade detection.
4. Compute portfolio gross return: `sum_i held_weights[t, i] * asset_returns[t, i]`.
5. Compute turnover: `sum_i abs(trades[t, i])`.
6. Apply return space cost models such as `FixedBpsOnTurnoverCost`.
7. Compute net returns and equity curves from `net_returns`.

### Trade and cash accounting
1. Apply constraints to target weights, then apply lag: `held_weights[t] = target_weights[t - (lag + 1)]`.
2. For each bar `t >= 1`:
   1. Compute equity before trades at the close of `t-1`: `cash + sum(shares * mark_price[t-1])`.
   2. Choose execution price at the close of `t-1`: `execution_prices[t-1]` if provided, otherwise `prices[t-1]`.
   3. Convert held weights to target dollar holdings: `dollar_target = weights[t] * equity_pre_trade`.
   4. Convert to target shares: `shares_target = dollar_target / execution_price`.
   5. If `allow_fractional_shares` is False, round to nearest integer shares.
   6. Compute trade shares: `trade_shares = shares_target - current_shares`.
   7. Compute trade notional: `abs(trade_shares) * execution_price`.
   8. Apply cash space trade costs at trade time and update cash:
      `cash = cash - sum(trade_shares * execution_price) - total_trade_cost`.
   9. Apply financing over the interval `(t-1, t)` using the post trade cash and short notional at `t-1`.
   10. Mark equity at the close of `t` using current shares and `prices[t]`.
3. Returns are computed from the equity series: `equity[t] / equity[t-1] - 1`, with `returns[0] = 0`.
`gross_returns` is reported as `net_returns + costs` where `costs` is the return space view of trade cash costs.

**Mark vs execution price**: `prices` is the mark price for valuation. Execution price defaults to `prices` but can be overridden via `ExecutionConfig.execution_prices`.

**Rebalance behavior**: when `rebalance_each_bar` is True, the portfolio is rebalanced each bar to the held weights. If False, it rebalances only when the held weights change.

## Cost models and units

### Interfaces
- **CostModel** operates in return space and is used by `backtest_positions` and `backtest_weights`.
  - Method: `compute(trades, prices, meta) -> np.ndarray`
- **TradeCostModel** operates in cash space and is used by `backtest_weights_with_cash_accounting`.
  - Method: `compute_cash_costs(trade_shares, execution_prices, meta) -> np.ndarray`

### Return space cost models
Used by `backtest_positions` and `backtest_weights`.
If a custom cost model uses the `prices` input, it should treat it as the execution price at the close of `t-1`.

- **FixedBpsCost** (single asset positions)
  - Unit: return space
  - Applied: per trade event
  - Formula: `costs = abs(trades) * bps / 1e4`

- **FixedBpsOnTurnoverCost** (multi asset weights)
  - Unit: return space
  - Applied: per bar from turnover
  - Turnover definition: `sum_i abs(trades[t, i])`
  - Formula: `costs[t] = turnover[t] * bps / 1e4`

### Cash space trade cost models
Used by `backtest_weights_with_cash_accounting`.

- **CommissionPerShareCost**
  - Unit: cash
  - Applied: per trade event
  - Formula: `abs(trade_shares) * commission_per_share`

- **HalfSpreadBpsCost**
  - Unit: cash
  - Applied: per trade event
  - Formula: `abs(trade_shares) * execution_price * half_spread_bps / 1e4`

- **CompositeTradeCostModel**
  - Unit: cash
  - Applied: per trade event
  - Behavior: sums component cash costs

## Configuration objects reference

### WeightConstraints
**Location**: `vectorised_backtesting.sim.constraints.WeightConstraints`

**Fields**
- `max_abs_weight: float | None = None`
- `gross_limit: float | None = None`
- `net_target: float | None = None`

**Behavior**
Applied row wise in order:
1) clip to `max_abs_weight`
2) shift to `net_target`
3) rescale to `gross_limit`

**Usage**
```python
constraints = WeightConstraints(max_abs_weight=0.3, gross_limit=1.0, net_target=0.0)
```

### ExecutionConfig
**Location**: `vectorised_backtesting.sim.execution.ExecutionConfig`

**Fields**
- `initial_equity: float = 1.0`
- `allow_fractional_shares: bool = True`
- `rebalance_each_bar: bool = True`
- `execution_prices: pandas.DataFrame | None = None`

**Usage**
```python
execution = ExecutionConfig(initial_equity=1.0, allow_fractional_shares=True)
```

### FinancingConfig
**Location**: `vectorised_backtesting.sim.execution.FinancingConfig`

**Fields**
- `cash_rate_annual: float | pandas.Series = 0.0`
- `borrow_rate_annual: float | pandas.Series = 0.0`
- `periods_per_year: int = 252`
Rates are annualised decimals and are applied per bar as `rate / periods_per_year`.

**Usage**
```python
financing = FinancingConfig(cash_rate_annual=0.02, borrow_rate_annual=0.03)
```

### OptimisationConstraints
**Location**: `vectorised_backtesting.optim.constraints.OptimisationConstraints`

**Fields**
- `max_abs_weight: float | None = None`
- `min_weight: float | None = None`
- `max_weight: float | None = None`
- `gross_limit: float | None = None`
- `groups: pandas.Series | dict[str, str] | None = None`
- `group_gross_limits: dict[str, float] | None = None`
- `group_net_limits: dict[str, tuple[float, float]] | None = None`
- `exposures: pandas.DataFrame | None = None`
- `exposure_targets: pandas.Series | None = None`
- `exposure_tolerances: pandas.Series | None = None`

**Behavior**
- Budget is enforced as `sum(weights) == net_target` by the solver.
- `max_abs_weight` applies elementwise absolute bounds.
- `min_weight` and `max_weight` apply elementwise box bounds.
- `gross_limit` applies `sum(abs(weights)) <= gross_limit`.
- Group limits require `groups` and apply either gross or net bounds.
- Exposure limits require `exposures`, `exposure_targets`, and `exposure_tolerances`.

**Usage**
```python
constraints = OptimisationConstraints(
    max_abs_weight=0.2,
    gross_limit=1.0,
)
```

## API reference

### backtest_positions
**Signature**
```python
backtest_positions(
    prices: pandas.Series | pandas.DataFrame,
    target_position: pandas.Series | pandas.DataFrame,
    lag: int = 1,
    cost_model: CostModel | None = None,
) -> BacktestResult
```

**Inputs**
- `prices` and `target_position` must be Series or single column DataFrames and must align on index.
- `lag` must be >= 0. A lag of 0 still applies the global timeline, so the target at `t-1` is used for returns at `t`.
- `target_position` may contain NaNs early; holdings are NaN until lagged values exist. NaN holdings are treated as zero for trade detection.
- `target_position` is a return space exposure, not shares.
- `prices` must be positive.

**Output**
Returns a `BacktestResult` with Series fields for prices, returns, target_position, holdings, trades, costs, and equity.

**Example**
```python
result = backtest_positions(prices, target, lag=1, cost_model=FixedBpsCost(5.0))
```

### backtest_weights
**Signature**
```python
backtest_weights(
    prices: pandas.DataFrame,
    target_weights: pandas.DataFrame,
    lag: int = 1,
    cost_model: CostModel | None = None,
    constraints: WeightConstraints | None = None,
) -> BacktestResult
```

**Inputs**
- `prices` and `target_weights` must be DataFrames and must align on index and columns.
- `lag` must be >= 0 and follows the global timeline.
- `target_weights` may contain NaNs early; held weights are NaN until lagged values exist.
- `target_weights` are return space weights.
- `prices` must be positive.

**Output**
Returns a `BacktestResult` with portfolio level Series and asset level DataFrames.

**Example**
```python
result = backtest_weights(prices, target_weights, lag=1)
```

### backtest_weights_with_cash_accounting
**Signature**
```python
backtest_weights_with_cash_accounting(
    prices: pandas.DataFrame,
    target_weights: pandas.DataFrame,
    lag: int = 1,
    constraints: WeightConstraints | None = None,
    execution: ExecutionConfig | None = None,
    trade_cost_model: TradeCostModel | None = None,
    financing: FinancingConfig | None = None,
) -> BacktestResult
```

**Inputs**
- `prices` and `target_weights` must be DataFrames and must align on index and columns.
- `lag` must be >= 0 and follows the global timeline.
- `constraints` are applied before lag.
- Execution prices default to `prices` if not provided.
- `target_weights` are converted to shares using execution prices at the close of `t-1`.
- `prices` and `execution_prices` must be positive.

**Output**
Returns a `BacktestResult` with shares, cash, execution prices, and trade cash costs.

**Example**
```python
execution = ExecutionConfig(initial_equity=1.0)
trade_costs = HalfSpreadBpsCost(half_spread_bps=10.0)
result = backtest_weights_with_cash_accounting(
    prices,
    target_weights,
    lag=1,
    execution=execution,
    trade_cost_model=trade_costs,
)
```

### signals.sma_crossover
**Signature**
```python
sma_crossover(
    prices: pandas.Series | pandas.DataFrame,
    fast: int,
    slow: int,
    long_only: bool = False,
) -> pandas.Series
```

**Behavior**
- Output is NaN until both the fast and slow SMAs are defined.
- After warmup, the signal is 1 when `fast_sma > slow_sma`.
- In long only mode, non long values are 0; in long short mode, non long values are -1.

## Results object reference

`BacktestResult` is a dataclass that provides core outputs plus optional mode specific fields. Use `to_frame()` for a portfolio level view and `trade_log()` for an audit log of trades.
Alias rules:
- `returns` is the asset level return matrix aligned to `prices`.
- `asset_returns` is an alias of `returns` for multi asset modes.
- In weight based modes, `target_position` aliases `target_weights`, and `holdings` aliases `held_weights`.

### Single asset positions fields
- Series: `prices`, `returns`, `target_position`, `holdings`, `trades`, `gross_returns`, `costs`, `net_returns`, `gross_equity`, `net_equity`, `turnover`

### Multi asset weights fields
- Asset level DataFrames: `prices`, `asset_returns`, `target_weights`, `held_weights`, `trades`
- Portfolio Series: `gross_returns`, `costs`, `net_returns`, `gross_equity`, `net_equity`, `turnover`

### Trade and cash accounting fields
- Asset level DataFrames: `prices`, `execution_prices`, `target_weights`, `held_weights`, `trade_shares`, `shares`, `trade_costs_cash_by_asset`
- Portfolio Series: `gross_returns`, `costs`, `net_returns`, `gross_equity`, `net_equity`, `turnover`
- Cash accounting Series: `cash`, `trade_notional`, `trade_costs_cash`, `financing_pnl`, `borrow_cost`
Turnover in trade and cash accounting is `trade_notional / equity_pre_trade` per bar.
In trade and cash accounting, `costs` is the return space view of cash costs: `trade_costs_cash / equity_pre_trade`.

### trade_log
- Single asset positions: columns `time`, `trade_size`, `side`, `price`, `estimated_cost`
- Multi asset weights: columns `time`, `asset`, `trade_size`, `side`, `price`, `estimated_cost`
- Trade and cash accounting: columns `time`, `asset`, `trade_shares`, `side`, `execution_price`, `trade_notional`, `estimated_cash_cost`
For return space modes, `price` in the trade log refers to the close of `t-1` where the trade is executed.

### to_frame
- Single asset positions: includes prices, returns, target_position, holdings, trades, costs, and equity.
- Multi asset weights and trade and cash accounting: includes portfolio Series and optional cash fields.

In trade and cash accounting, equity is computed as `cash + sum(shares * mark_price)` each bar. Returns are `equity[t] / equity[t-1] - 1`.
Trade shares at index `t` are executed at the close of `t-1`, so `trade_log` reports execution prices from `t-1`.

## Optimiser reference

### Analytic solvers
- `mean_variance_weights(mu, cov, risk_aversion=1.0, net_target=0.0, ridge=1e-8)`
- `minimum_variance_weights(cov, net_target=0.0, ridge=1e-8)`

### Estimators
- `returns_from_prices(prices)`
- `estimate_mu(returns, ew_span=60)`
- `estimate_cov(returns, ew_span=60)`

### Constrained solver
- `solve_mean_variance(...)` uses a cvxpy backend when constraints are provided.
- Install with `pip install "vectorised-backtesting[optim]"`.
- If cvxpy is not installed, the solver raises `ImportError` with an installation hint.

### Constraint coverage
The constrained solver supports:
- box constraints
- gross exposure limits
- group gross and net limits
- exposure targets with tolerances

## Examples notebook map
See `examples/examples.ipynb` for a single notebook containing:
- single asset positions with timing and cost alignment
- multi asset weights with turnover costs
- trade and cash accounting with trade costs
- analytic optimiser usage
- constrained optimiser usage when cvxpy is available

## Troubleshooting

### Notebook imports
- Use an editable install: `pip install -e .`
- Confirm the kernel uses the same environment: `python -c "import sys; print(sys.executable)"`

### Conda environments
- Install ipykernel in the environment and select it in Jupyter.

## API stability and deprecation policy
Public API includes symbols exported from `vectorised_backtesting.__init__`. Renames introduce aliases and deprecation notes before removal. The project follows semantic versioning once a stable API is established.

## Roadmap
- expanded execution models and slippage variants
- turnover penalties and transaction cost objectives in optimisation
- additional performance analytics
