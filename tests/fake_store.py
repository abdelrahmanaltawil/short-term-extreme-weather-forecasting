"""A stand-in for the research data store that serves the three datasets the study reads.

`FakeStore.load` answers `research_store.load` the way the real loader does for these
datasets: its signature, the registry's columns and dtypes, one station, intervals selected by
their UTC start (start inclusive, end exclusive) and sorted by it, the snapshot in ``attrs``,
and `LookupError` for a dataset with no rows or a request no stored fragment covers. Tests hold
the stored rows in UTC, as the store does; `observation_rows` and `hly01_rows` put values on
ECCC's local-standard-time hour labels the way the store's ingesters did, including HLY01's
one-hour-late clock and its tenths of a millimetre. `research_store.describe` is a pure
registry lookup and stays real, so units and variable names are the store's own.

The end-to-end test imports this module in a subprocess, so it depends on nothing but pandas,
NumPy and research_store.
"""

from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from research_store import StorageModel, TemporalKind, describe
from research_store.foundation.registry import DEFAULT_REGISTRY

OBSERVATIONS = "eccc_climate_hourly_observations"
PRECIPITATION = "eccc_hly01_observations"
STATIONS = "eccc_station_inventory"
RAIN = "precipitation_amount_1h"
CLIMATE_ID = "6153301"  # HAMILTON RBG CS
TIMEZONE = "America/Toronto"
# ECCC labels each hour by its end in local standard time, all year: UTC - 5 h in Toronto.
STANDARD_OFFSET = pd.Timedelta(hours=-5)
HOUR = pd.Timedelta(hours=1)
SNAPSHOTS = {
    OBSERVATIONS: "snap_fake_observations",
    PRECIPITATION: "snap_fake_precipitation",
    STATIONS: "snap_fake_stations",
}
# The climate-hourly annotations, as the service reports this station.
ANNOTATIONS = {"source_station_id": "27529", "record_flag": ""}
# The real loader's row guard; the study never changes it.
MAX_ROWS = 25_000_000
# The synthetic record: the analysis period (local standard time) spans the switch to daylight
# saving time on 2020-03-08, and the store holds one more day on either side of it.
SYNTHETIC_PERIOD = ("2020-02-01 00:00", "2020-04-01 00:00")
SYNTHETIC_STORED = ("2020-01-31 00:00", "2020-04-02 00:00")
SYNTHETIC_SEED = 20200201
WET_SHARE = 0.2
# One storm far above every other wet hour, which the outlier bound removes.
OUTLIER_HOUR, OUTLIER_MM = pd.Timestamp("2020-02-20 14:00"), 60.0


@dataclass(frozen=True)
class Request:
    """One `load` call as the loader made it."""

    dataset: str
    entity: str | None
    variables: tuple[str, ...]
    start: pd.Timestamp | None
    end: pd.Timestamp | None
    store: object


@dataclass
class FakeStore:
    """The stored rows of each dataset, served in the store's schema.

    `observations` and `precipitation` hold ``time_start`` and ``time_end`` (UTC) and store
    variables; a variable a row lacks is served as missing. `stations` is the inventory. Like
    the real store, each dataset is kept in one fragment per UTC year of its rows: a dataset
    without rows has no snapshot, and a request that reaches no fragment is refused.
    """

    observations: pd.DataFrame
    precipitation: pd.DataFrame
    stations: pd.DataFrame = field(
        default_factory=lambda: pd.DataFrame(
            {"entity_id": [CLIMATE_ID], "timezone_name": [TIMEZONE]}
        )
    )
    requests: list[Request] = field(default_factory=list)

    def load(
        self,
        dataset,
        *,
        entity=None,
        variable=None,
        start=None,
        end=None,
        snapshot=None,
        include_provenance=False,
        limit=None,
        max_rows=MAX_ROWS,
        store=None,
        registry=DEFAULT_REGISTRY,
    ):
        # The study reads the latest snapshot, whole; the real loader would act on these.
        unused = (snapshot, include_provenance, limit, max_rows, registry)
        assert unused == (None, False, None, MAX_ROWS, DEFAULT_REGISTRY), unused
        spec = describe(dataset)  # an undeclared dataset raises KeyError, as the store does
        selected = list(spec.variable_names) if variable is None else list(variable)
        unknown = sorted(set(selected) - set(spec.variable_names))
        if unknown:
            raise KeyError(f"Unknown variables: {unknown}")
        self.requests.append(
            Request(dataset, entity, tuple(selected), _utc(start), _utc(end), store)
        )
        rows = {OBSERVATIONS: self.observations, PRECIPITATION: self.precipitation}.get(dataset)
        if rows is None:
            if self.stations.empty:
                raise LookupError(f"No committed snapshot for dataset {dataset!r}")
            frame = self.stations[self.stations["entity_id"] == entity]
            frame = frame.reindex(columns=["entity_id", *selected]).reset_index(drop=True)
            frame["entity_id"] = frame["entity_id"].astype("string")
        else:
            _require_fragments(dataset, rows, _utc(start), _utc(end))
            frame = _served_intervals(spec, rows, entity, selected, _utc(start), _utc(end))
        frame.attrs = {"dataset_id": dataset, "snapshot_id": SNAPSHOTS[dataset]}
        return frame


def _require_fragments(dataset, rows, start, end) -> None:
    """Refuse a request the way the real catalogue does when it selects no fragment."""
    if rows.empty:
        raise LookupError(f"No committed snapshot for dataset {dataset!r}")
    for _, starts in rows["time_start"].groupby(rows["time_start"].dt.year):
        if (end is None or starts.min() < end) and (start is None or starts.max() >= start):
            return
    raise LookupError(f"Snapshot {SNAPSHOTS[dataset]!r} has no committed fragments for {dataset!r}")


def _served_intervals(spec, rows, entity, selected, start, end) -> pd.DataFrame:
    """The rows of one station whose interval starts in [start, end), sorted by start."""
    assert spec.temporal_kind is TemporalKind.INTERVAL
    keep = np.full(len(rows), entity == CLIMATE_ID)
    if start is not None:
        keep &= (rows["time_start"] >= start).to_numpy()
    if end is not None:
        keep &= (rows["time_start"] < end).to_numpy()
    rows = rows[keep].sort_values("time_start", kind="stable").reset_index(drop=True)
    frame = pd.DataFrame(
        {
            "entity_id": pd.array([CLIMATE_ID] * len(rows), dtype="string"),
            "time_start": rows["time_start"].dt.as_unit("us"),
            "time_end": rows["time_end"].dt.as_unit("us"),
        }
    )
    for name in selected:
        variable = spec.variable(name)
        if variable.dtype == "float64":
            values = (
                rows[name].to_numpy(dtype=float) if name in rows else np.full(len(rows), np.nan)
            )
            frame[name] = values
        else:
            frame[name] = pd.array(
                rows[name] if name in rows else [pd.NA] * len(rows), dtype="string"
            )
        if variable.quality_field:
            flags = np.where(pd.isna(frame[name]), "M", "")
            frame[variable.quality_field] = pd.array(flags, dtype="string")
    if spec.storage_model is StorageModel.WIDE:
        for annotation in spec.annotations:
            frame[annotation.name] = pd.array(
                [ANNOTATIONS[annotation.name]] * len(rows), dtype="string"
            )
    return frame


def _utc(value) -> pd.Timestamp | None:
    if value is None:
        return None
    moment = pd.Timestamp(value)
    return moment.tz_localize("UTC") if moment.tzinfo is None else moment.tz_convert("UTC")


# --- placing values on the store's clock ------------------------------------------------------


def _utc_of(labels: pd.DatetimeIndex) -> pd.DatetimeIndex:
    """The UTC instant of each local-standard-time label."""
    return (pd.DatetimeIndex(labels) - STANDARD_OFFSET).tz_localize("UTC")


def observation_rows(values: pd.DataFrame) -> pd.DataFrame:
    """Climate-hourly rows: the hour labelled H is the interval ending at H, in UTC.

    Args:
        values: Store variables indexed by ECCC's hour label (local standard time).
    """
    ends = _utc_of(values.index)
    rows = values.reset_index(drop=True)
    rows.insert(0, "time_end", ends)
    rows.insert(0, "time_start", ends - HOUR)
    return rows


def hly01_rows(precipitation_mm: pd.Series) -> pd.DataFrame:
    """HLY01 one-hour rows: filed one hour late, in tenths of a millimetre times 0.1.

    The hour labelled H is stored as the interval starting at H (the defect the store
    documents). HLY01 records tenths and the store multiplies by 0.1, so 0.3 mm comes back
    as 3 * 0.1 = 0.30000000000000004. NaN is a row flagged missing.

    Args:
        precipitation_mm: Hourly totals [mm] indexed by ECCC's hour label.
    """
    starts = _utc_of(precipitation_mm.index)
    tenths = np.round(precipitation_mm.to_numpy(dtype=float) * 10)
    return pd.DataFrame({"time_start": starts, "time_end": starts + HOUR, RAIN: tenths * 0.1})


def subhourly_rows(labels: pd.DatetimeIndex, minutes: int, value: float) -> pd.DataFrame:
    """HLY01 rows of 5- or 15-minute intervals, which the study must not read as hours."""
    starts = _utc_of(labels)
    return pd.DataFrame(
        {"time_start": starts, "time_end": starts + pd.Timedelta(minutes=minutes), RAIN: value}
    )


def store_of(weather: pd.DataFrame, precipitation_mm: pd.Series) -> FakeStore:
    """A store holding climate-hourly values and HLY01 totals, both by ECCC hour label."""
    return FakeStore(observation_rows(weather), hly01_rows(precipitation_mm))


def stations(timezones: list) -> pd.DataFrame:
    """Inventory rows of the station, one per timezone given."""
    return pd.DataFrame({"entity_id": [CLIMATE_ID] * len(timezones), "timezone_name": timezones})


# --- the synthetic record -------------------------------------------------------------------


@dataclass(frozen=True)
class SyntheticRecord:
    """Two months of a synthetic station, as published, indexed by ECCC's hour label.

    `weather` holds the climate-hourly values the service returns (store variable names);
    hours the service does not return are absent. `precipitation` holds HLY01's totals [mm];
    NaN is a row flagged missing, and hours without a row are absent. Both agree wherever
    both observed precipitation; some hours only one of them observed.
    """

    weather: pd.DataFrame
    precipitation: pd.Series

    @classmethod
    def generate(cls) -> "SyntheticRecord":
        rng = np.random.default_rng(SYNTHETIC_SEED)
        labels = pd.date_range(*SYNTHETIC_STORED, freq="h", inclusive="left")
        count = len(labels)
        wet = rng.random(count) < WET_SHARE
        amounts = np.round(0.1 + rng.gamma(0.7, 1.8, count), 1)
        totals = pd.Series(np.where(wet, amounts, 0.0), index=labels)
        totals[OUTLIER_HOUR] = OUTLIER_MM
        published = totals.copy()
        # ECCC later revised some hours to missing in the service; HLY01 still has them.
        published[rng.random(count) < 0.02] = np.nan
        hly01 = totals.copy()
        hly01[rng.random(count) < 0.03] = np.nan  # rows flagged missing
        # An hour HLY01 lacks is read as missing even where the service has a value.
        hly01 = hly01[rng.random(count) >= 0.02]

        temperature = np.round(rng.normal(2.0, 6.0, count), 1)
        speed = rng.integers(0, 40, count).astype(float)
        weather = pd.DataFrame(
            {
                "air_temperature": temperature,
                "dew_point_temperature": np.round(temperature - np.abs(rng.normal(3, 2, count)), 1),
                "relative_humidity": rng.integers(40, 101, count).astype(float),
                RAIN: published.to_numpy(),
                # Degrees true; the store leaves the direction of a calm hour missing.
                "wind_direction": np.where(speed == 0, np.nan, rng.integers(1, 37, count) * 10.0),
                "wind_speed": speed,
                "visibility": np.nan,  # not reported by the station
                "station_pressure": np.round(rng.normal(99.5, 0.8, count), 2),
                # Humidex is reported only in warm hours and wind chill only in cold ones,
                # so the two never overlap and their correlation is undefined.
                "humidex": np.where(temperature >= 8, np.round(temperature + 4), np.nan),
                "wind_chill": np.where(temperature <= -3, np.round(temperature - 6), np.nan),
            },
            index=labels,
        )
        weather = weather[rng.random(count) >= 0.01]  # hours the service does not return
        return cls(weather, hly01)

    def store(self) -> FakeStore:
        return store_of(self.weather, self.precipitation)

    def period_hours(self) -> pd.DatetimeIndex:
        return pd.date_range(*SYNTHETIC_PERIOD, freq="h", inclusive="left", name="time")
