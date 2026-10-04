"""Rainfall classes, the sigma rule, and the invariants of the validated hourly records."""

import dataclasses
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import LabelEncoder

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import preprocessing
from helpers.definitions.value_domain import (
    CLASS_CODES,
    SIGMA_LEVELS,
    TIME_INDEX,
    CleanRecord,
    RainfallClass,
    RawRecord,
    RecordSources,
    SigmaLimits,
    StoreSnapshot,
    WeatherVariable,
    is_wet,
)

# A wet-hour mean and standard deviation whose limits are exact in binary: 1.5, 2.5, 3.5 mm.
LIMITS = SigmaLimits(wet_mean=0.5, wet_std=1.0)


def hours(count: int, start: str = "2020-01-01 01:00") -> pd.DatetimeIndex:
    return pd.date_range(start, periods=count, freq="h", name=TIME_INDEX)


def sources() -> RecordSources:
    return RecordSources(
        observations=StoreSnapshot("eccc_climate_hourly_observations", "snap_observations"),
        precipitation=StoreSnapshot("eccc_hly01_observations", "snap_precipitation"),
        climate_stations=StoreSnapshot("eccc_station_inventory", "snap_stations"),
        timezone_name="America/Toronto",
        utc_offset_hours=-5.0,
    )


def hourly(precipitation: list[float], start: str = "2020-01-01 01:00") -> pd.DataFrame:
    """Consecutive hours with precipitation and temperature."""
    index = hours(len(precipitation), start)
    return pd.DataFrame(
        {
            WeatherVariable.PRECIPITATION.value: precipitation,
            WeatherVariable.TEMPERATURE.value: np.arange(len(index), dtype=float),
        },
        index=index,
    )


# --- rainfall classes ---------------------------------------------------------------------------


def test_classes_are_listed_in_intensity_order():
    assert [str(rainfall_class) for rainfall_class in RainfallClass] == [
        "No-Rainfall",
        "1 sigma",
        "2 sigma",
        "3 sigma",
    ]


def test_class_codes_are_the_label_encoder_codes_of_the_published_models():
    names = [str(rainfall_class) for rainfall_class in RainfallClass]

    encoded = LabelEncoder().fit(names).transform(names)

    assert [rainfall_class.code for rainfall_class in RainfallClass] == encoded.tolist()


@pytest.mark.parametrize("rainfall_class", list(RainfallClass))
def test_a_class_is_found_from_its_code(rainfall_class):
    assert RainfallClass.from_code(rainfall_class.code) is rainfall_class


@pytest.mark.parametrize("code", [-1, 4, 2.5])
def test_a_code_of_no_class_is_rejected(code):
    with pytest.raises(ValueError, match="No rainfall class has code"):
        RainfallClass.from_code(code)


def test_codes_number_the_classes_from_zero():
    assert sorted(CLASS_CODES.values()) == list(range(len(RainfallClass)))


def test_weather_variables_are_the_study_names_the_loader_maps_from_the_store():
    assert set(preprocessing.STORE_VARIABLES) == set(WeatherVariable)
    assert all(variable == variable.name.lower() for variable in WeatherVariable)


def test_missing_hours_are_not_wet():
    precipitation = pd.Series([np.nan, 0.0, 0.1, -0.0])

    assert is_wet(precipitation).tolist() == [False, False, True, False]


# --- sigma limits -------------------------------------------------------------------------------


def test_limits_are_the_mean_plus_whole_standard_deviations():
    assert LIMITS.limits == (1.5, 2.5, 3.5)
    assert len(LIMITS.limits) == SIGMA_LEVELS


@pytest.mark.parametrize(
    ("precipitation", "expected"),
    [
        (0.0, RainfallClass.NO_RAINFALL),
        (0.1, RainfallClass.ONE_SIGMA),
        (1.5, RainfallClass.ONE_SIGMA),  # exactly the first limit
        (np.nextafter(1.5, 2.0), RainfallClass.TWO_SIGMA),
        (2.5, RainfallClass.TWO_SIGMA),  # exactly the second limit
        (np.nextafter(2.5, 3.0), RainfallClass.THREE_SIGMA),
        (3.5, RainfallClass.THREE_SIGMA),  # the third limit bounds no class
        (40.0, RainfallClass.THREE_SIGMA),  # far above the third limit
    ],
)
def test_each_class_ends_at_its_limit_inclusive(precipitation, expected):
    (rainfall_class,) = LIMITS.classify(pd.Series([precipitation]))

    assert rainfall_class is expected


def test_classes_keep_the_hours_of_the_precipitation():
    precipitation = pd.Series([0.0, 2.0], index=hours(2))

    classes = LIMITS.classify(precipitation)

    assert classes.index.equals(precipitation.index)
    assert classes.name == "rainfall_class"


@pytest.mark.parametrize("value", [np.nan, np.inf, -0.1])
def test_only_observed_nonnegative_precipitation_is_classified(value):
    with pytest.raises(ValueError, match="finite, nonnegative"):
        LIMITS.classify(pd.Series([0.0, value]))


@pytest.mark.parametrize(
    ("mean", "std", "message"),
    [
        (np.nan, 1.0, "finite"),
        (1.0, np.inf, "finite"),
        (1.0, 0.0, "positive standard deviation"),
        (1.0, -1.0, "positive standard deviation"),
    ],
)
def test_sigma_limits_need_a_finite_mean_and_positive_deviation(mean, std, message):
    with pytest.raises(ValueError, match=message):
        SigmaLimits(wet_mean=mean, wet_std=std)


def test_sigma_limits_are_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        LIMITS.wet_std = 2.0


# --- store provenance ---------------------------------------------------------------------------


@pytest.mark.parametrize(("name", "snapshot"), [("", "snap"), ("dataset", None), ("dataset", "")])
def test_a_store_snapshot_names_its_dataset_and_snapshot(name, snapshot):
    with pytest.raises(ValueError, match="must be a non-empty string"):
        StoreSnapshot(name, snapshot)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"timezone_name": ""}, "timezone_name"),
        ({"utc_offset_hours": np.nan}, "utc_offset_hours"),
    ],
)
def test_record_sources_need_a_timezone_and_a_finite_offset(change, message):
    with pytest.raises(ValueError, match=message):
        dataclasses.replace(sources(), **change)


# --- the raw record -----------------------------------------------------------------------------


def test_raw_record_needs_a_row_for_every_hour_of_its_period():
    with_gap = hourly([0.0, 1.0, 2.0]).drop(hours(3)[1])

    with pytest.raises(ValueError, match="one row for every hour"):
        RawRecord(with_gap, sources())


def test_raw_record_keeps_missing_precipitation():
    raw = RawRecord(hourly([0.0, np.nan, 2.0]), sources())

    assert raw.precipitation.isna().tolist() == [False, True, False]


def test_raw_record_values_cannot_be_written():
    raw = RawRecord(hourly([0.0, 1.0]), sources())

    with pytest.raises(ValueError, match="read-only"):
        raw.hourly.iloc[0, 0] = 5.0
    assert raw.hourly.iloc[0, 0] == 0.0


def test_raw_record_values_cannot_be_filled_in_place():
    raw = RawRecord(hourly([0.0, np.nan]), sources())

    with pytest.raises(ValueError, match="read-only"):
        raw.hourly.fillna(0.0, inplace=True)


def test_raw_record_is_detached_from_the_frame_it_was_built_from():
    frame = hourly([0.0, 1.0])
    raw = RawRecord(frame, sources())

    frame.iloc[0, 0] = 9.0

    assert raw.precipitation.iloc[0] == 0.0


@pytest.mark.parametrize(
    ("frame", "message"),
    [
        (hourly([0.0]).tz_localize("UTC"), "naive local standard time"),
        (hourly([0.0]).rename_axis("datetime"), "index must be named 'time'"),
        (hourly([0.0, 1.0]).iloc[::-1], "unique, increasing timestamps"),
        (hourly([0.0]).assign(snow_depth=1.0), "not weather variables: \\['snow_depth'\\]"),
        (hourly([0.0]).drop(columns="precipitation"), "must have a precipitation column"),
        (hourly([0.0]).assign(temperature=np.inf), "infinite values"),
        (hourly([-0.1]), "negative precipitation"),
    ],
    ids=["aware", "index name", "decreasing", "unknown column", "no precipitation", "inf", "neg"],
)
def test_raw_record_rejects_frames_that_are_not_hourly_weather(frame, message):
    with pytest.raises(ValueError, match=message):
        RawRecord(frame, sources())


# --- the clean record ---------------------------------------------------------------------------


def split_at(bound: float, precipitation: list[float]) -> dict:
    """Hourly and removed frames of the given hours, split at the bound as cleaning does."""
    frame = hourly(precipitation)
    outlier = frame[WeatherVariable.PRECIPITATION] > bound
    return {
        "hourly": frame[~outlier],
        "removed_outliers": frame[outlier],
        "outlier_bound_mm": bound,
    }


def test_clean_record_holds_the_hours_on_each_side_of_the_bound():
    record = CleanRecord(**split_at(10.0, [0.0, 10.0, 12.0, 3.0]))

    assert record.precipitation.tolist() == [0.0, 10.0, 3.0]
    assert record.removed_outliers.index.tolist() == [hours(4)[2]]


def test_clean_record_may_have_gaps_between_its_hours():
    frame = hourly([0.0, 1.0, 2.0]).drop(hours(3)[1])

    record = CleanRecord(frame, frame.iloc[:0], 10.0)

    assert len(record.hourly) == 2


def test_clean_record_rejects_an_hour_both_analysed_and_removed():
    parts = split_at(10.0, [0.0, 12.0])
    parts["hourly"] = hourly([0.0, 1.0])

    with pytest.raises(ValueError, match="1 hours both analysed and removed"):
        CleanRecord(**parts)


@pytest.mark.parametrize(
    ("kept", "removed"),
    [([0.0, 12.0], []), ([0.0], [10.0]), ([0.0], [9.0])],
    ids=["kept above", "removed at bound", "removed below"],
)
def test_clean_record_outliers_are_exactly_the_hours_above_the_bound(kept, removed):
    frame = hourly(kept + removed)

    with pytest.raises(ValueError, match="exactly the hours above the bound"):
        CleanRecord(frame.iloc[: len(kept)], frame.iloc[len(kept) :], 10.0)


def test_clean_record_needs_precipitation_in_every_analysed_hour():
    frame = hourly([0.0, np.nan])

    with pytest.raises(ValueError, match="precipitation in every hour"):
        CleanRecord(frame, frame.iloc[:0], 10.0)


def test_clean_record_needs_a_finite_bound():
    frame = hourly([0.0])

    with pytest.raises(ValueError, match="outlier_bound_mm must be finite"):
        CleanRecord(frame, frame.iloc[:0], np.nan)


def test_clean_record_frames_share_their_columns():
    parts = split_at(10.0, [0.0, 12.0])
    parts["removed_outliers"] = parts["removed_outliers"][["precipitation"]]

    with pytest.raises(ValueError, match="must have the columns of hourly"):
        CleanRecord(**parts)


def test_clean_record_values_cannot_be_written():
    record = CleanRecord(**split_at(10.0, [0.0, 12.0]))

    with pytest.raises(ValueError, match="read-only"):
        record.hourly.iloc[0, 0] = 1.0
    with pytest.raises(ValueError, match="read-only"):
        record.removed_outliers.iloc[0, 0] = 1.0
