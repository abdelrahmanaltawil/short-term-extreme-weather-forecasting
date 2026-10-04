"""Descriptive statistics and the augmented Dickey-Fuller stationarity test of a series."""

from dataclasses import dataclass

import pandas as pd
from statsmodels.tsa.stattools import adfuller


@dataclass(frozen=True)
class DescriptiveStatistics:
    """Count, mean, sample standard deviation, extremes and quartiles; missing values excluded.

    Every statistic but the count is NaN for a series without values, and the standard
    deviation is NaN for a single value.
    """

    count: int
    mean: float
    std: float  # ddof = 1
    min: float
    q25: float
    median: float
    q75: float
    max: float


@dataclass(frozen=True)
class StationarityTest:
    """Augmented Dickey-Fuller test with a constant; lags chosen by AIC (statsmodels defaults)."""

    statistic: float
    p_value: float
    used_lags: int
    n_observations: int
    critical_1pct: float
    critical_5pct: float
    critical_10pct: float


def stationarity(series: pd.Series) -> StationarityTest:
    """The ADF unit-root test of the series in its row order; a small p-value means stationary."""
    statistic, p_value, used_lags, n_observations, critical, _ = adfuller(series)
    return StationarityTest(
        statistic=float(statistic),
        p_value=float(p_value),
        used_lags=int(used_lags),
        n_observations=int(n_observations),
        critical_1pct=float(critical["1%"]),
        critical_5pct=float(critical["5%"]),
        critical_10pct=float(critical["10%"]),
    )


def describe(series: pd.Series) -> DescriptiveStatistics:
    """The descriptive statistics of pandas' ``describe()`` for a numeric series."""
    statistics = series.describe()
    return DescriptiveStatistics(
        count=int(statistics["count"]),
        mean=float(statistics["mean"]),
        std=float(statistics["std"]),
        min=float(statistics["min"]),
        q25=float(statistics["25%"]),
        median=float(statistics["50%"]),
        q75=float(statistics["75%"]),
        max=float(statistics["max"]),
    )
