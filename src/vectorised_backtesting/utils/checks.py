from __future__ import annotations

from typing import Tuple

import numpy as np
import pandas as pd


def validate_lag(lag: int) -> None:
    if not isinstance(lag, int):
        raise TypeError("lag must be an integer")
    if lag < 0:
        raise ValueError("lag must be >= 0")


def _to_frame(obj: pd.Series | pd.DataFrame, name: str) -> pd.DataFrame:
    if isinstance(obj, pd.Series):
        series = obj.copy()
        if series.name is None:
            series = series.rename(name)
        return series.to_frame()
    if isinstance(obj, pd.DataFrame):
        return obj.copy()
    raise TypeError(f"{name} must be a pandas Series or DataFrame")


def _ensure_single_asset(df: pd.DataFrame, name: str) -> pd.DataFrame:
    if df.shape[1] != 1:
        raise ValueError(f"{name} must have exactly one column for single-asset mode")
    return df


def normalize_inputs(
    prices: pd.Series | pd.DataFrame,
    target_position: pd.Series | pd.DataFrame,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    prices_df = _ensure_single_asset(_to_frame(prices, "prices"), "prices")
    target_df = _ensure_single_asset(
        _to_frame(target_position, "target_position"), "target_position"
    )

    if not prices_df.index.equals(target_df.index):
        raise ValueError("prices and target_position indices must align")

    return prices_df, target_df


def to_2d_array(df: pd.DataFrame, name: str) -> np.ndarray:
    if df.shape[1] != 1:
        raise ValueError(f"{name} must have exactly one column for single-asset mode")
    array = df.to_numpy(dtype=float)
    if array.ndim == 1:
        array = array.reshape(-1, 1)
    return array


def to_2d_matrix(df: pd.DataFrame, name: str) -> np.ndarray:
    if not isinstance(df, pd.DataFrame):
        raise TypeError(f"{name} must be a pandas DataFrame")
    array = df.to_numpy(dtype=float)
    if array.ndim != 2:
        raise ValueError(f"{name} must be a 2D array")
    return array


def validate_weights_inputs(
    prices: pd.DataFrame, target_weights: pd.DataFrame
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    if not isinstance(prices, pd.DataFrame):
        raise TypeError("prices must be a pandas DataFrame")
    if not isinstance(target_weights, pd.DataFrame):
        raise TypeError("target_weights must be a pandas DataFrame")

    if not prices.index.equals(target_weights.index):
        raise ValueError("prices and target_weights indices must align")
    if not prices.columns.equals(target_weights.columns):
        raise ValueError("prices and target_weights columns must align")

    return prices.copy(), target_weights.copy()
