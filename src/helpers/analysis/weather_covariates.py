"""The weather covariates the multivariate LSTM reads beside each window's class codes.

Covariate window ``i`` holds hours ``i .. i + L - 1`` of the analysed record, the hours class
window ``i`` reads, and never its target hour ``i + L``. Every value labelled H belongs to the
hour ending at H: the precipitation is that hour's total, and a covariate is read at its end.
The latest reading a window holds is therefore taken no later than the start of the hour it
forecasts. Windows that span gaps in the record jump in their covariates exactly as in their
codes.

Each covariate is standardised with the mean and population standard deviation of its
observed values in the hours the training windows read, the first ``n_train + L - 1``
analysed hours: no validation or test target, and no hour that only validation or test
windows read, shapes the scaling. A missing value is the training mean (0 after
standardising) and a flag channel marks it, so every window the other classifiers read is
kept and no later value fills an earlier one.
"""

import math
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from helpers.analysis.sequence_dataset import SequenceDataset, Split
from helpers.definitions.value_domain import WeatherVariable

# Temperature, relative humidity and station pressure; none is missing in any validation or
# test hour of the shipped record. Left out:
# - dew point: fixed by temperature and relative humidity, and missing in the same hours;
# - humidex and wind chill: ECCC formulas of temperature, dew point and wind, reported only
#   in warm or in cold hours;
# - visibility: the station never reports it;
# - wind: its speed is missing in 97 test hours, a flag only 21 training hours would teach,
#   and it added nothing beside these three in the design-time screens;
# - precipitation: so that weather is the only difference from the published LSTM.
COVARIATES = (
    WeatherVariable.TEMPERATURE,
    WeatherVariable.RELATIVE_HUMIDITY,
    WeatherVariable.STATION_PRESSURE,
)
# Each covariate's standardised value, then a flag that is 1 where it was not observed.
COVARIATE_CHANNELS = 2 * len(COVARIATES)


@dataclass(frozen=True)
class CovariateScale:
    """A covariate's mean and standard deviation over the hours the training windows read."""

    covariate: WeatherVariable
    mean: float  # in the covariate's unit
    std: float  # population (ddof = 0), as scikit-learn's StandardScaler
    observed_training_hours: int

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mean) and math.isfinite(self.std) and self.std > 0):
            raise ValueError(
                f"{self.covariate} was observed in {self.observed_training_hours} hours of the "
                f"training windows with standard deviation {self.std}; it cannot be standardised."
            )


@dataclass(frozen=True)
class MultivariateDataset:
    """The stage-05 dataset and the covariates of the hours its windows were cut from.

    The covariates' scales are derived at construction from the hours the training windows
    read.

    Raises:
        ValueError: The columns are not COVARIATES; the hours are out of time order, or from
            the L-th on are not the class windows' targets; or a covariate takes fewer than
            two distinct values in the hours the training windows read.
    """

    classes: SequenceDataset  # the very object stages 06-08 read
    hourly: pd.DataFrame  # COVARIATES of each analysed hour, in their units; NaN where missing
    # In COVARIATES order; derived from hourly once, so the two cannot disagree.
    scales: tuple[CovariateScale, ...] = field(init=False)

    def __post_init__(self) -> None:
        if tuple(self.hourly.columns) != COVARIATES:
            raise ValueError(f"The hourly columns must be {list(COVARIATES)}.")
        hours = self.hourly.index
        splits = list(self.classes.splits.values())
        target_times = splits[0].target_times.append([split.target_times for split in splits[1:]])
        # The classes keep no time of the first L hours; time order at least puts them first.
        in_time_order = hours.is_monotonic_increasing and hours.is_unique
        if not (in_time_order and hours[self.classes.sequence_length :].equals(target_times)):
            raise ValueError("The hours are not the ones the class windows were cut from.")
        training_hours = self.hourly.iloc[: training_window_hours(self.classes)]
        for covariate in COVARIATES:
            # Not std > 0: a constant whose floating-point mean is inexact has a std near 1e-14.
            if training_hours[covariate].nunique() < 2:
                raise ValueError(
                    f"{covariate} has fewer than two distinct values in the "
                    f"{training_hours[covariate].count()} hours of the training windows that "
                    "observe it; it cannot be standardised."
                )
        scales = tuple(
            CovariateScale(
                covariate,
                mean=float(training_hours[covariate].mean()),
                std=float(training_hours[covariate].std(ddof=0)),
                observed_training_hours=int(training_hours[covariate].notna().sum()),
            )
            for covariate in COVARIATES
        )
        object.__setattr__(self, "scales", scales)

    def windows(self, split: Split) -> np.ndarray:
        """The covariate windows of a split: row i holds the hours its class window i reads.

        Derived on demand, so the hourly covariates stay their only copy.

        Returns:
            (windows, L, COVARIATE_CHANNELS) float32, read-only.
        """
        every_window = np.lib.stride_tricks.sliding_window_view(
            covariate_channels(self.hourly, self.scales), self.classes.sequence_length, axis=0
        ).transpose(0, 2, 1)
        windows = np.ascontiguousarray(every_window[self._positions(split)])
        windows.setflags(write=False)
        return windows

    def windows_with_imputed_hours(self, split: Split) -> np.ndarray:
        """How many windows of a split read a missing, hence filled, value of each covariate.

        Returns:
            (len(COVARIATES),) int64, in COVARIATES order.
        """
        reads_missing = np.lib.stride_tricks.sliding_window_view(
            self.hourly.isna().to_numpy(), self.classes.sequence_length, axis=0
        ).any(axis=2)
        return reads_missing[self._positions(split)].sum(axis=0)

    def _positions(self, split: Split) -> slice:
        """Where a split's windows lie among all windows, which run in time order."""
        splits = list(self.classes.splits)
        start = sum(len(self.classes.splits[earlier]) for earlier in splits[: splits.index(split)])
        return slice(start, start + len(self.classes.splits[split]))


def build_multivariate_dataset(
    hourly: pd.DataFrame, classes: SequenceDataset
) -> MultivariateDataset:
    """The covariates of the analysed hours, scaled on the hours the training windows read.

    Args:
        hourly: Every analysed hour (at least the COVARIATES columns), the hours the class
            windows were cut from.
        classes: The stage-05 windows of those hours.

    Raises:
        ValueError: As MultivariateDataset: a covariate is never observed, or is constant, in
            the hours the training windows read, or the hours do not match the class windows.
    """
    return MultivariateDataset(classes, hourly[list(COVARIATES)].copy())


def training_window_hours(classes: SequenceDataset) -> int:
    """How many of the first analysed hours the training windows read.

    The last training window reads up to hour ``n_train + L - 2``; the next hour is the last
    training target, and validation targets start one hour later. No validation or test
    target, and no hour that only validation or test windows read, is among them.
    """
    return len(classes.train) + classes.sequence_length - 1


def covariate_channels(hourly: pd.DataFrame, scales: tuple[CovariateScale, ...]) -> np.ndarray:
    """(hours, COVARIATE_CHANNELS) float32: standardised values, 0 where missing, then the flags.

    Args:
        hourly: The covariates of each hour, in their units; NaN where missing.
        scales: One per covariate, in the order of the channels.
    """
    values = hourly[[scale.covariate for scale in scales]].to_numpy(dtype=np.float64)
    means = np.array([scale.mean for scale in scales])
    stds = np.array([scale.std for scale in scales])
    missing = np.isnan(values)
    standardised = np.where(missing, 0.0, (values - means) / stds)
    return np.concatenate([standardised, missing], axis=1).astype(np.float32)
