"""Rainfall classes, weather variables and the validated hourly records the stages share.

The research data store is translated into these types at the boundary (`preprocessing`); the
stages only ever see them. Records that a single analysis module produces and reads live
beside it.
"""

import math
from dataclasses import dataclass
from enum import StrEnum

import numpy as np
import pandas as pd

# Limits mean + k * std for k = 1..SIGMA_LEVELS; the published framework uses three.
SIGMA_LEVELS = 3
# Index name of every hourly table: naive local standard time, as ECCC reports it.
TIME_INDEX = "time"
# Name of the rainfall class in every table and series of classes.
CLASS_COLUMN = "rainfall_class"
# Name of the hourly precipitation [mm] in every saved table.
PRECIPITATION_COLUMN = "precipitation_mm"
# The length of every observation the study reads, and the step between the hours of a period.
HOUR = pd.Timedelta(hours=1)


class RainfallClass(StrEnum):
    """Hourly rainfall class of the 3-sigma transformation, in intensity order."""

    NO_RAINFALL = "No-Rainfall"
    ONE_SIGMA = "1 sigma"
    TWO_SIGMA = "2 sigma"
    THREE_SIGMA = "3 sigma"

    @property
    def code(self) -> int:
        """Integer code the forecasting models read and predict."""
        return CLASS_CODES[self]

    @classmethod
    def from_code(cls, code: int) -> "RainfallClass":
        """The class a model's integer code stands for."""
        for rainfall_class, class_code in CLASS_CODES.items():
            if class_code == code:
                return rainfall_class
        raise ValueError(f"No rainfall class has code {code!r}.")


# The published models were trained on sklearn LabelEncoder codes, which sort the labels
# alphabetically. The CNN and the random forest read codes as numbers, so this order is part
# of the published models, not a presentation choice.
CLASS_CODES = {
    RainfallClass.ONE_SIGMA: 0,
    RainfallClass.TWO_SIGMA: 1,
    RainfallClass.THREE_SIGMA: 2,
    RainfallClass.NO_RAINFALL: 3,
}


class WeatherVariable(StrEnum):
    """Hourly weather variables of an ECCC climate station, named as the study names them."""

    TEMPERATURE = "temperature"  # °C
    DEW_POINT_TEMPERATURE = "dew_point_temperature"  # °C
    RELATIVE_HUMIDITY = "relative_humidity"  # %
    PRECIPITATION = "precipitation"  # mm in the hour
    WIND_DIRECTION = "wind_direction"  # degrees true; missing when the wind is calm
    WIND_SPEED = "wind_speed"  # km/h
    VISIBILITY = "visibility"  # km
    STATION_PRESSURE = "station_pressure"  # kPa
    HUMIDEX = "humidex"
    WIND_CHILL = "wind_chill"


class RecordSeries(StrEnum):
    """Precipitation series of the station record that the statistics describe."""

    RAW = "raw"  # every observed hour of the period
    RAW_WET_HOURS = "raw_wet_hours"
    CLEANED = "cleaned"  # the analysed hours, outliers removed
    CLEANED_WET_HOURS = "cleaned_wet_hours"


def is_wet(precipitation: pd.Series) -> pd.Series:
    """Hours with rainfall: observed precipitation above zero (missing hours are not wet)."""
    return precipitation > 0


@dataclass(frozen=True)
class SigmaLimits:
    """Mean and sample standard deviation of the wet hours, and the classes they define."""

    wet_mean: float  # mm
    wet_std: float  # mm, ddof = 1

    def __post_init__(self) -> None:
        if not (math.isfinite(self.wet_mean) and math.isfinite(self.wet_std)):
            raise ValueError("SigmaLimits need a finite wet-hour mean and standard deviation.")
        if self.wet_std <= 0:
            raise ValueError(f"SigmaLimits need a positive standard deviation; got {self.wet_std}.")

    @property
    def limits(self) -> tuple[float, ...]:
        """The limits mean + k * std for k = 1..SIGMA_LEVELS [mm]."""
        return tuple(self.wet_mean + k * self.wet_std for k in range(1, SIGMA_LEVELS + 1))

    def classify(self, precipitation: pd.Series) -> pd.Series:
        """The rainfall class of each hour.

        Zero is No-Rainfall; up to the first limit is 1 sigma; up to the second is 2 sigma;
        everything above the second limit is 3 sigma. The third limit bounds no class: the
        published code labelled hours above it 3 sigma as well.

        Args:
            precipitation: Observed hourly precipitation [mm], finite and nonnegative.

        Returns:
            RainfallClass values with the input's index, named `CLASS_COLUMN`.
        """
        values = precipitation.to_numpy(dtype=float)
        if not np.all(np.isfinite(values)) or np.any(values < 0):
            raise ValueError("Only finite, nonnegative precipitation can be classified.")
        one_sigma, two_sigma, _ = self.limits
        classes = np.select(
            [values == 0, values <= one_sigma, values <= two_sigma],
            [RainfallClass.NO_RAINFALL, RainfallClass.ONE_SIGMA, RainfallClass.TWO_SIGMA],
            default=RainfallClass.THREE_SIGMA,
        )
        return pd.Series(classes, index=precipitation.index, name=CLASS_COLUMN).map(RainfallClass)


@dataclass(frozen=True)
class StoreSnapshot:
    """A dataset of the research data store and the snapshot of it that was read."""

    dataset_name: str
    snapshot_id: str

    def __post_init__(self) -> None:
        for name in ("dataset_name", "snapshot_id"):
            value = getattr(self, name)
            if not isinstance(value, str) or not value:
                raise ValueError(f"StoreSnapshot.{name} must be a non-empty string; got {value!r}.")


@dataclass(frozen=True)
class RecordSources:
    """Where the record's values and clock came from, so a run can name what it read."""

    observations: StoreSnapshot  # every weather variable but the record's precipitation
    precipitation: StoreSnapshot  # the record's hourly precipitation, compared with the above
    climate_stations: StoreSnapshot  # the station inventory that gave the timezone
    timezone_name: str  # IANA timezone of the station
    utc_offset_hours: float  # its standard offset: local standard time = UTC + offset

    def __post_init__(self) -> None:
        if not isinstance(self.timezone_name, str) or not self.timezone_name:
            raise ValueError("RecordSources.timezone_name must be a non-empty string.")
        if not math.isfinite(self.utc_offset_hours):
            raise ValueError("RecordSources.utc_offset_hours must be finite.")


@dataclass(frozen=True)
class RawRecord:
    """Every hour of the analysis period, before any cleaning, and where the values came from.

    `hourly` has one row per hour of the period, indexed by naive local standard time
    (``time``, consecutive hours), and one float column per WeatherVariable; missing
    observations are NaN. Its value arrays are read-only, which stops writes into them but
    not every change to the frame (see `_read_only`), so stages must not modify it.
    """

    hourly: pd.DataFrame
    sources: RecordSources

    def __post_init__(self) -> None:
        _check_hourly(self.hourly, "RawRecord.hourly")
        steps = self.hourly.index[1:] - self.hourly.index[:-1]
        if (steps != HOUR).any():
            raise ValueError("RawRecord.hourly must have one row for every hour of its period.")
        object.__setattr__(self, "hourly", _read_only(self.hourly))

    @property
    def precipitation(self) -> pd.Series:
        """Hourly precipitation [mm]; NaN where it was not observed."""
        return self.hourly[WeatherVariable.PRECIPITATION]


@dataclass(frozen=True)
class CleanRecord:
    """The hours the study analyses: precipitation observed and not an outlier.

    Missing hours are dropped, not filled, so consecutive rows can be further apart than an
    hour. Both frames have the RawRecord columns and no hour in common. Their value arrays
    are read-only, which stops writes into them but not every change to the frames (see
    `_read_only`), so stages must not modify them.
    """

    hourly: pd.DataFrame
    removed_outliers: pd.DataFrame
    outlier_bound_mm: float

    def __post_init__(self) -> None:
        _check_hourly(self.hourly, "CleanRecord.hourly")
        _check_hourly(self.removed_outliers, "CleanRecord.removed_outliers")
        if not self.removed_outliers.columns.equals(self.hourly.columns):
            raise ValueError("CleanRecord.removed_outliers must have the columns of hourly.")
        both = self.hourly.index.intersection(self.removed_outliers.index)
        if not both.empty:
            raise ValueError(
                f"CleanRecord has {len(both)} hours both analysed and removed, first {both[0]}."
            )
        if not math.isfinite(self.outlier_bound_mm):
            raise ValueError("CleanRecord.outlier_bound_mm must be finite.")
        kept = self.hourly[WeatherVariable.PRECIPITATION]
        removed = self.removed_outliers[WeatherVariable.PRECIPITATION]
        if kept.isna().any():
            raise ValueError("CleanRecord.hourly must have precipitation in every hour.")
        if (kept > self.outlier_bound_mm).any() or (removed <= self.outlier_bound_mm).any():
            raise ValueError("CleanRecord outliers must be exactly the hours above the bound.")
        object.__setattr__(self, "hourly", _read_only(self.hourly))
        object.__setattr__(self, "removed_outliers", _read_only(self.removed_outliers))

    @property
    def precipitation(self) -> pd.Series:
        """Hourly precipitation [mm] of the analysed hours."""
        return self.hourly[WeatherVariable.PRECIPITATION]


def _check_hourly(frame: pd.DataFrame, name: str) -> None:
    index = frame.index
    if not isinstance(index, pd.DatetimeIndex) or index.tz is not None:
        raise ValueError(f"{name} must be indexed by naive local standard time.")
    if index.name != TIME_INDEX:
        raise ValueError(f"{name} index must be named {TIME_INDEX!r}.")
    if not index.is_unique or not index.is_monotonic_increasing:
        raise ValueError(f"{name} must have unique, increasing timestamps.")
    unknown = sorted(set(frame.columns) - set(WeatherVariable))
    if unknown:
        raise ValueError(f"{name} has columns that are not weather variables: {unknown}.")
    if WeatherVariable.PRECIPITATION not in frame.columns:
        raise ValueError(f"{name} must have a precipitation column.")
    values = frame.to_numpy(dtype=float)
    if np.isinf(values).any():
        raise ValueError(f"{name} contains infinite values.")
    if (frame[WeatherVariable.PRECIPITATION] < 0).any():
        raise ValueError(f"{name} contains negative precipitation.")


def _read_only(frame: pd.DataFrame) -> pd.DataFrame:
    """A copy of the frame whose value arrays are read-only.

    Writing into the arrays raises: setting an element (``frame.iloc[i, j] = x``, ``.loc``,
    ``.at``) or changing values in place (``fillna``, ``clip`` or ``replace`` with
    ``inplace=True``). Replacing whole columns does not raise and changes the values
    (``frame[column] = values``, ``frame.loc[:, column] = values``, ``frame.update(other)``);
    reshaping in place (``drop`` or ``sort_index`` with ``inplace=True``) does not raise either.
    """
    columns = {}
    for column in frame.columns:
        values = frame[column].to_numpy(dtype=float, copy=True)
        values.setflags(write=False)
        columns[str(column)] = values
    return pd.DataFrame(columns, index=frame.index.copy(), copy=False)
