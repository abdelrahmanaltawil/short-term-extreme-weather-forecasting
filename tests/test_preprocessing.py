"""Loading the station record from the research data store, and cleaning it.

The store is the fake in `tests/fake_store.py`: rows held in UTC exactly as the store's
ingesters wrote them, served in the registry's schema.
"""

import dataclasses
import inspect
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import research_store
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import preprocessing
from helpers.definitions import config
from helpers.definitions.value_domain import TIME_INDEX, WeatherVariable
from tests.fake_store import (
    CLIMATE_ID,
    HOUR,
    OBSERVATIONS,
    PRECIPITATION,
    RAIN,
    SNAPSHOTS,
    STATIONS,
    SYNTHETIC_PERIOD,
    FakeStore,
    hly01_rows,
    observation_rows,
    stations,
    store_of,
    subhourly_rows,
)

SHIPPED_CONFIG = Path(__file__).resolve().parents[1] / "data/inputs/config/config.yaml"
# The registry's name of each study variable in the climate-hourly dataset.
STORE_NAMES = {
    WeatherVariable.TEMPERATURE: "air_temperature",
    WeatherVariable.DEW_POINT_TEMPERATURE: "dew_point_temperature",
    WeatherVariable.RELATIVE_HUMIDITY: "relative_humidity",
    WeatherVariable.WIND_DIRECTION: "wind_direction",
    WeatherVariable.WIND_SPEED: "wind_speed",
    WeatherVariable.VISIBILITY: "visibility",
    WeatherVariable.STATION_PRESSURE: "station_pressure",
    WeatherVariable.HUMIDEX: "humidex",
    WeatherVariable.WIND_CHILL: "wind_chill",
}
REAL_DESCRIBE = research_store.describe
REAL_LOAD = research_store.load


def data_settings(tmp_path: Path, period=SYNTHETIC_PERIOD) -> config.DataConfig:
    """The shipped data settings for another period; the store path is never opened."""
    mapping = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))
    data = mapping["data"]
    data["store_path"] = str(tmp_path / "store")
    data["period"] = {"start": period[0], "end": period[1]}
    return config.from_mapping(mapping).data


def labels(start: str, count: int) -> pd.DatetimeIndex:
    return pd.date_range(start, periods=count, freq="h")


def tiny_store(precipitation: list[float], start: str = "2020-01-01 01:00") -> FakeStore:
    """Both datasets reporting the same hourly precipitation, and a temperature every hour."""
    index = labels(start, len(precipitation))
    totals = pd.Series(precipitation, index=index, dtype=float)
    weather = pd.DataFrame({"air_temperature": np.arange(len(index), 0.0, -1.0), RAIN: totals})
    return store_of(weather, totals)


def tiny_period(count: int, start: str = "2020-01-01 01:00") -> tuple[str, str]:
    end = pd.Timestamp(start) + count * HOUR
    return (start, f"{end:%Y-%m-%d %H:%M}")


def shifted(store: FakeStore, hours: int) -> FakeStore:
    """The same values stored for a station `hours` further behind UTC than Toronto's."""
    for role in ("observations", "precipitation"):
        rows = getattr(store, role)
        setattr(
            store,
            role,
            rows.assign(
                time_start=rows["time_start"] + hours * HOUR,
                time_end=rows["time_end"] + hours * HOUR,
            ),
        )
    return store


@pytest.fixture
def loaded(serve, synthetic, tmp_path):
    """The synthetic store and the record loaded from it."""
    store = serve(synthetic.store())
    return store, preprocessing.load_record(data_settings(tmp_path))


# --- the store fake ------------------------------------------------------------------------------


def test_the_fake_store_takes_exactly_the_real_loaders_arguments():
    def parameters(function) -> list[tuple]:
        signature = inspect.signature(function).parameters.values()
        return [(item.name, item.kind, item.default) for item in signature if item.name != "self"]

    assert parameters(FakeStore.load) == parameters(REAL_LOAD)


# --- the period and the requests ----------------------------------------------------------------


def test_record_has_one_row_for_every_hour_of_the_period(loaded, synthetic):
    _, raw = loaded

    assert raw.hourly.index.equals(synthetic.period_hours())


def test_record_has_every_study_variable(loaded):
    _, raw = loaded

    assert set(raw.hourly.columns) == set(WeatherVariable)


def test_store_is_read_inventory_then_observations_then_precipitation(loaded):
    store, _ = loaded

    assert [request.dataset for request in store.requests] == [
        STATIONS,
        OBSERVATIONS,
        PRECIPITATION,
    ]
    assert {request.entity for request in store.requests} == {CLIMATE_ID}


def test_every_read_goes_to_the_configured_store(loaded, tmp_path):
    store, _ = loaded

    assert {request.store for request in store.requests} == {tmp_path / "store"}


def test_inventory_is_asked_only_for_the_timezone(loaded):
    store, _ = loaded

    assert store.requests[0].variables == ("timezone_name",)


def test_observations_are_asked_for_every_study_variable_by_its_store_name(loaded):
    store, _ = loaded

    assert set(store.requests[1].variables) == {*STORE_NAMES.values(), RAIN}


@pytest.mark.parametrize(
    ("position", "start", "end"),
    [
        # The hour labelled 00:00 LST ends at 05:00 UTC, so it starts at 04:00 UTC.
        (1, "2020-02-01 04:00+00:00", "2020-04-01 04:00+00:00"),
        # HLY01 files that hour one hour late: as the interval starting at 05:00 UTC.
        (2, "2020-02-01 05:00+00:00", "2020-04-01 05:00+00:00"),
    ],
    ids=["observations", "precipitation"],
)
def test_each_dataset_is_asked_for_the_period_on_its_own_clock(loaded, position, start, end):
    store, _ = loaded

    request = store.requests[position]

    assert (request.start, request.end) == (pd.Timestamp(start), pd.Timestamp(end))


# --- values on their hours ----------------------------------------------------------------------


@pytest.mark.parametrize("variable", list(STORE_NAMES), ids=str)
def test_weather_variables_are_the_climate_hourly_values_of_each_hour(loaded, synthetic, variable):
    _, raw = loaded

    expected = synthetic.weather[STORE_NAMES[variable]].reindex(raw.hourly.index)

    np.testing.assert_array_equal(raw.hourly[variable].to_numpy(), expected.to_numpy())


def test_precipitation_is_hly01_on_its_one_hour_late_clock(loaded, synthetic):
    _, raw = loaded

    expected = synthetic.precipitation.reindex(raw.hourly.index)

    np.testing.assert_array_equal(raw.precipitation.to_numpy(), expected.to_numpy())


def test_hours_without_a_row_in_the_store_are_missing(loaded, synthetic):
    _, raw = loaded

    absent = raw.hourly.index.difference(synthetic.weather.index)

    assert len(absent) > 0
    assert raw.hourly.loc[absent, WeatherVariable.TEMPERATURE].isna().all()


def test_an_hour_only_climate_hourly_observed_has_no_precipitation(serve, tmp_path):
    store = tiny_store([0.0, 1.2, 0.4])
    store.precipitation = store.precipitation.drop(index=1)
    serve(store)

    raw = preprocessing.load_record(data_settings(tmp_path, tiny_period(3)))

    assert raw.precipitation.isna().tolist() == [False, True, False]


def test_hly01_totals_are_restored_to_the_published_tenths(serve, tmp_path):
    serve(tiny_store([0.3, 0.7, 2.3, 0.0]))

    raw = preprocessing.load_record(data_settings(tmp_path, tiny_period(4)))

    assert raw.precipitation.tolist() == [0.3, 0.7, 2.3, 0.0]


def test_hly01_rows_flagged_missing_are_missing(serve, tmp_path):
    store = tiny_store([0.2, 0.0, 0.5])
    store.precipitation.loc[1, RAIN] = np.nan
    serve(store)

    raw = preprocessing.load_record(data_settings(tmp_path, tiny_period(3)))

    assert raw.precipitation.isna().tolist() == [False, True, False]


def test_hly01_intervals_shorter_than_an_hour_are_ignored(serve, tmp_path):
    store = tiny_store([0.2, 0.0, 0.5])
    hours = labels("2020-01-01 01:00", 3)
    store.precipitation = pd.concat(
        [store.precipitation, subhourly_rows(hours, 5, 9.9), subhourly_rows(hours, 15, 9.9)]
    )
    serve(store)

    raw = preprocessing.load_record(data_settings(tmp_path, tiny_period(3)))

    assert raw.precipitation.tolist() == [0.2, 0.0, 0.5]


# Hours around the 2020 daylight-saving changes in Toronto. Local standard time is UTC - 5 h
# all year, so the store's UTC clock maps onto it without gaps or repeats.
DAYLIGHT_SAVING_HOURS = [
    ("2020-01-15 06:00", "2020-01-15 01:00"),  # winter: the civil clock also reads 01:00
    ("2020-07-15 06:00", "2020-07-15 01:00"),  # summer: the civil clock reads 02:00
    ("2020-03-08 07:00", "2020-03-08 02:00"),  # a local hour the civil clock skips
    ("2020-11-01 06:00", "2020-11-01 01:00"),  # the civil clock reads 01:00 twice ...
    ("2020-11-01 07:00", "2020-11-01 02:00"),  # ... local standard time never repeats
]


def day_of(label: str) -> tuple[str, str]:
    day = pd.Timestamp(label).normalize()
    return (f"{day:%Y-%m-%d %H:%M}", f"{day + pd.Timedelta(days=1):%Y-%m-%d %H:%M}")


@pytest.mark.parametrize(("utc", "label"), DAYLIGHT_SAVING_HOURS)
def test_an_observation_is_labelled_by_the_end_of_its_hour_in_local_standard_time(
    serve, tmp_path, utc, label
):
    end = pd.Timestamp(utc, tz="UTC")
    day = pd.date_range(*day_of(label), freq="h", inclusive="left")
    observation = pd.DataFrame({"time_start": [end - HOUR], "time_end": [end], "wind_speed": [7.0]})
    serve(FakeStore(observation, hly01_rows(pd.Series(0.0, index=day))))

    raw = preprocessing.load_record(data_settings(tmp_path, day_of(label)))

    observed = raw.hourly[WeatherVariable.WIND_SPEED].dropna()
    assert observed.index.tolist() == [pd.Timestamp(label)]


@pytest.mark.parametrize(("utc", "label"), DAYLIGHT_SAVING_HOURS)
def test_an_hly01_total_is_labelled_one_hour_before_the_end_of_its_interval(
    serve, tmp_path, utc, label
):
    # HLY01's interval of the hour labelled H starts at H: the hour ends one hour earlier.
    start = pd.Timestamp(utc, tz="UTC")
    day = pd.date_range(*day_of(label), freq="h", inclusive="left")
    total = pd.DataFrame({"time_start": [start], "time_end": [start + HOUR], RAIN: [1.5]})
    serve(FakeStore(observation_rows(pd.DataFrame({"wind_speed": 3.0}, index=day)), total))

    raw = preprocessing.load_record(data_settings(tmp_path, day_of(label)))

    assert raw.precipitation.dropna().index.tolist() == [pd.Timestamp(label)]


def test_record_is_indexed_by_naive_local_standard_time(loaded):
    _, raw = loaded

    assert raw.hourly.index.tz is None
    assert raw.hourly.index.name == TIME_INDEX


def test_record_names_the_snapshots_and_the_clock_it_was_read_with(loaded):
    _, raw = loaded

    sources = dataclasses.asdict(raw.sources)

    assert sources == {
        "observations": {"dataset_name": OBSERVATIONS, "snapshot_id": SNAPSHOTS[OBSERVATIONS]},
        "precipitation": {"dataset_name": PRECIPITATION, "snapshot_id": SNAPSHOTS[PRECIPITATION]},
        "climate_stations": {"dataset_name": STATIONS, "snapshot_id": SNAPSHOTS[STATIONS]},
        "timezone_name": "America/Toronto",
        "utc_offset_hours": -5.0,
    }


# --- what the store must hold -------------------------------------------------------------------


def test_a_store_that_does_not_exist_is_reported_and_not_created(tmp_path):
    settings = data_settings(tmp_path)

    with pytest.raises(FileNotFoundError, match="Store catalogue does not exist"):
        preprocessing.load_record(settings)
    assert not settings.store_path.exists()


@pytest.mark.parametrize(
    "constant", ["STATIONS_DATASET", "OBSERVATIONS_DATASET", "PRECIPITATION_DATASET"]
)
def test_a_dataset_the_installed_store_does_not_declare_is_refused_as_undeclared(
    serve, synthetic, tmp_path, monkeypatch, constant
):
    # A research store installed from a revision without the dataset. KeyError is a
    # LookupError, so it must not be reported as a dataset waiting to be ingested.
    serve(synthetic.store())
    monkeypatch.setattr(preprocessing, constant, "no_such_dataset")

    with pytest.raises(KeyError, match="no_such_dataset"):
        preprocessing.load_record(data_settings(tmp_path))


def describe_without(dataset: str, variable: str):
    """The registry lookup, except that one dataset does not declare one variable."""

    def describe(name, **options):
        spec = REAL_DESCRIBE(name, **options)
        if name != dataset:
            return spec
        variables = tuple(item for item in spec.variables if item.name != variable)
        return dataclasses.replace(spec, variables=variables)

    return describe


def test_a_study_variable_the_installed_store_does_not_declare_is_refused(
    serve, synthetic, tmp_path, monkeypatch
):
    serve(synthetic.store())
    monkeypatch.setattr(
        research_store, "describe", describe_without(OBSERVATIONS, "air_temperature")
    )

    with pytest.raises(KeyError, match="air_temperature"):
        preprocessing.load_record(data_settings(tmp_path))


@pytest.mark.parametrize(
    ("role", "dataset"),
    [("observations", OBSERVATIONS), ("precipitation", PRECIPITATION), ("stations", STATIONS)],
)
def test_a_dataset_the_store_does_not_hold_is_refused_with_the_way_to_ingest_it(
    serve, synthetic, tmp_path, role, dataset
):
    store = synthetic.store()
    setattr(store, role, getattr(store, role).iloc[:0])
    serve(store)

    with pytest.raises(ValueError, match=f"holds no {dataset}") as refused:
        preprocessing.load_record(data_settings(tmp_path))
    assert f"No committed snapshot for dataset '{dataset}'" in str(refused.value)
    assert "paper/REPRODUCE.md" in str(refused.value)


@pytest.mark.parametrize(
    "period",
    [("2030-01-01 00:00", "2030-02-01 00:00"), ("2001-06-01 00:00", "2001-06-02 00:00")],
    ids=["after the record", "before the record"],
)
def test_a_period_outside_the_stored_record_is_refused_with_the_setting_to_change(
    serve, synthetic, tmp_path, period
):
    serve(synthetic.store())
    start, end = (f"{hour}:00" for hour in period)

    with pytest.raises(
        ValueError,
        match=re.escape(
            f"holds no {OBSERVATIONS} for climate station {CLIMATE_ID} from {start} to {end} "
            "(local standard time)"
        ),
    ) as refused:
        preprocessing.load_record(data_settings(tmp_path, period))
    assert "has no committed fragments" in str(refused.value)
    assert "data.period" in str(refused.value)


def describe_with_unit(dataset: str, variable: str, unit: str):
    """The registry lookup, except that one variable is declared in another unit."""

    def describe(name, **options):
        spec = REAL_DESCRIBE(name, **options)
        if name != dataset:
            return spec
        variables = tuple(
            dataclasses.replace(item, unit=unit) if item.name == variable else item
            for item in spec.variables
        )
        return dataclasses.replace(spec, variables=variables)

    return describe


@pytest.mark.parametrize(
    ("dataset", "variable", "unit"),
    [
        (OBSERVATIONS, "wind_direction", "10 degree"),  # the bulk files' tens of degrees
        (OBSERVATIONS, "air_temperature", "degF"),
        (OBSERVATIONS, RAIN, "0.1 mm"),
        (PRECIPITATION, RAIN, "in"),
    ],
)
def test_a_variable_stored_in_another_unit_is_refused(
    serve, synthetic, tmp_path, monkeypatch, dataset, variable, unit
):
    serve(synthetic.store())
    monkeypatch.setattr(research_store, "describe", describe_with_unit(dataset, variable, unit))

    with pytest.raises(ValueError, match=f"{dataset}.{variable} is in '{unit}'"):
        preprocessing.load_record(data_settings(tmp_path))


def without_values(rows: pd.DataFrame) -> pd.DataFrame:
    """The same rows with every value missing, as the store serves flagged observations."""
    values = [column for column in rows.columns if not column.startswith("time_")]
    return rows.assign(**{column: np.nan for column in values})


@pytest.mark.parametrize(
    ("empty", "message"),
    [
        ({"observations": without_values}, f"{OBSERVATIONS} has no observed"),
        ({"precipitation": without_values}, f"{PRECIPITATION} has no observed"),
    ],
    ids=["observations: all missing", "hly01: all M"],
)
def test_a_dataset_without_an_observed_value_in_the_period_is_refused(
    serve, synthetic, tmp_path, empty, message
):
    store = synthetic.store()
    for role, change in empty.items():
        setattr(store, role, change(getattr(store, role)))
    serve(store)

    with pytest.raises(ValueError, match=message):
        preprocessing.load_record(data_settings(tmp_path))


def test_hly01_with_only_intervals_shorter_than_an_hour_has_no_precipitation(
    serve, synthetic, tmp_path
):
    store = synthetic.store()
    store.precipitation = subhourly_rows(synthetic.period_hours(), 15, 0.4)
    serve(store)

    with pytest.raises(ValueError, match=f"{PRECIPITATION} has no observed precipitation"):
        preprocessing.load_record(data_settings(tmp_path))


def middle(rows: pd.DataFrame, count: int) -> pd.DataFrame:
    """Rows from the middle of the stored record, well inside the period."""
    return rows.iloc[len(rows) // 2 : len(rows) // 2 + count]


@pytest.mark.parametrize("role", ["observations", "precipitation"])
def test_a_repeated_hour_is_refused(serve, synthetic, tmp_path, role):
    store = synthetic.store()
    rows = getattr(store, role)
    setattr(store, role, pd.concat([rows, middle(rows, 2)]))
    serve(store)
    dataset = {"observations": OBSERVATIONS, "precipitation": PRECIPITATION}[role]

    with pytest.raises(ValueError, match=f"{dataset} repeats 2 hours of climate station"):
        preprocessing.load_record(data_settings(tmp_path))


def test_an_hour_that_is_not_a_whole_hour_of_the_period_is_refused(serve, synthetic, tmp_path):
    store = synthetic.store()
    half = pd.Timedelta(minutes=30)
    store.observations = store.observations.assign(
        time_start=store.observations["time_start"] + half,
        time_end=store.observations["time_end"] + half,
    )
    serve(store)

    with pytest.raises(ValueError, match="hours that are not whole hours of the period"):
        preprocessing.load_record(data_settings(tmp_path))


# --- the two precipitation records must agree ---------------------------------------------------


def test_a_precipitation_value_revised_in_one_dataset_is_refused(serve, tmp_path):
    store = tiny_store([0.0, 1.2, 0.4])
    store.observations.loc[2, RAIN] = 0.5
    serve(store)

    with pytest.raises(
        ValueError, match="report different precipitation in 1 of the 3 hours both observed"
    ) as refused:
        preprocessing.load_record(data_settings(tmp_path, tiny_period(3)))
    assert "first 2020-01-01 03:00:00" in str(refused.value)


def test_a_total_only_hly01_holds_is_kept_unchecked(serve, tmp_path):
    # The check compares hours both datasets observed; nothing else is compared.
    store = tiny_store([0.0, 1.2, 0.4])
    store.observations.loc[1, RAIN] = np.nan
    serve(store)

    raw = preprocessing.load_record(data_settings(tmp_path, tiny_period(3)))

    assert raw.precipitation.tolist() == [0.0, 1.2, 0.4]


def test_a_corrected_hly01_clock_is_refused_instead_of_shifting_precipitation(
    serve, synthetic, tmp_path
):
    # Once HLY01 files each total at the hour it ends, the one-hour delay would misplace it.
    corrected = synthetic.precipitation.set_axis(synthetic.precipitation.index - HOUR)
    store = synthetic.store()
    store.precipitation = hly01_rows(corrected)
    serve(store)

    with pytest.raises(ValueError, match="report different precipitation"):
        preprocessing.load_record(data_settings(tmp_path))


# --- the station inventory ----------------------------------------------------------------------


@pytest.mark.parametrize(
    ("inventory", "message"),
    [
        (stations(["America/Toronto"] * 2), f"{STATIONS} has 2 rows"),
        (
            pd.DataFrame({"entity_id": ["6153302"], "timezone_name": ["America/Toronto"]}),
            f"{STATIONS} has 0 rows for climate station {CLIMATE_ID}",
        ),
        (stations([None]), f"{STATIONS} has no timezone for climate station {CLIMATE_ID}"),
        (stations([np.nan]), "has no timezone"),
        (stations([""]), "has no timezone"),
        (stations(["Mars/Olympus_Mons"]), "Unknown station timezone 'Mars/Olympus_Mons'"),
    ],
    ids=["two rows", "only another station", "None", "NaN", "empty", "unknown"],
)
def test_the_inventory_must_give_the_station_one_known_timezone(
    serve, synthetic, tmp_path, inventory, message
):
    store = synthetic.store()
    store.stations = inventory
    serve(store)

    with pytest.raises(ValueError, match=message):
        preprocessing.load_record(data_settings(tmp_path))


def test_a_period_across_a_change_of_standard_offset_is_refused(serve, synthetic, tmp_path):
    # Yukon kept UTC - 7 h all year from 2020-11-01; its standard offset had been UTC - 8 h.
    store = synthetic.store()
    store.stations = stations(["America/Whitehorse"])
    serve(store)
    period = ("2020-10-01 00:00", "2020-12-01 00:00")

    with pytest.raises(ValueError, match=r"changes during the period \(UTC -8 h, -7 h\)"):
        preprocessing.load_record(data_settings(tmp_path, period))


def test_a_period_whose_first_hour_began_before_a_change_of_offset_is_refused(
    serve, synthetic, tmp_path
):
    # The hour labelled 2020-11-01 00:00 is the last hour of 31 October, at UTC - 8 h.
    store = synthetic.store()
    store.stations = stations(["America/Whitehorse"])
    serve(store)
    period = ("2020-11-01 00:00", "2020-11-02 00:00")

    with pytest.raises(ValueError, match=r"changes during the period \(UTC -8 h, -7 h\)"):
        preprocessing.load_record(data_settings(tmp_path, period))


@pytest.mark.parametrize(
    ("start", "standard_offset"),
    [("2020-10-31 22:00", -8.0), ("2020-11-01 01:00", -7.0)],
    ids=["ending as the offset changes", "starting an hour after the change"],
)
def test_a_period_on_one_side_of_a_change_of_offset_keeps_that_offset(
    serve, tmp_path, start, standard_offset
):
    store = shifted(tiny_store([0.0, 0.4], start), int(-5 - standard_offset))
    store.stations = stations(["America/Whitehorse"])
    serve(store)

    raw = preprocessing.load_record(data_settings(tmp_path, tiny_period(2, start)))

    assert raw.sources.utc_offset_hours == standard_offset
    assert raw.precipitation.tolist() == [0.0, 0.4]


def test_a_timezone_whose_standard_offset_is_undetermined_is_refused(serve, synthetic, tmp_path):
    # Troll station shifts two hours in summer, so its standard offset cannot be told apart.
    # The period's first hour began on 31 May, the first day checked.
    store = synthetic.store()
    store.stations = stations(["Antarctica/Troll"])
    serve(store)
    period = ("2020-06-01 00:00", "2020-06-02 00:00")

    with pytest.raises(ValueError, match="has no determinable standard offset on 2020-05-31"):
        preprocessing.load_record(data_settings(tmp_path, period))


def test_a_timezone_without_daylight_saving_keeps_its_offset(serve, tmp_path):
    store = shifted(tiny_store([0.0, 0.4]), 1)
    store.stations = stations(["America/Regina"])  # UTC - 6 h all year
    serve(store)

    raw = preprocessing.load_record(data_settings(tmp_path, tiny_period(2)))

    assert raw.sources.utc_offset_hours == -6.0
    assert raw.precipitation.tolist() == [0.0, 0.4]


# --- cleaning -----------------------------------------------------------------------------------


def load_tiny(serve, tmp_path, precipitation: list[float]):
    serve(tiny_store(precipitation))
    return preprocessing.load_record(data_settings(tmp_path, tiny_period(len(precipitation))))


def test_cleaning_drops_hours_without_precipitation_instead_of_filling_them(serve, tmp_path):
    raw = load_tiny(serve, tmp_path, [0.0, np.nan, 0.4, np.nan, 0.0])

    clean = preprocessing.clean_record(raw, 29.0)

    assert clean.hourly.index.tolist() == raw.hourly.index[[0, 2, 4]].tolist()


def test_outlier_bound_is_q3_plus_the_multiplier_times_the_wet_hour_iqr(serve, tmp_path):
    wet = [0.1, 0.2, 0.4, 0.8, 1.6, 30.0]
    raw = load_tiny(serve, tmp_path, [0.0, *wet, 0.0, np.nan])

    clean = preprocessing.clean_record(raw, 2.0)

    # Linear quantiles of the six wet hours: Q1 at position 1.25, Q3 at position 3.75.
    q1 = 0.2 + 0.25 * (0.4 - 0.2)
    q3 = 0.8 + 0.75 * (1.6 - 0.8)
    assert clean.outlier_bound_mm == pytest.approx(q3 + 2.0 * (q3 - q1), rel=1e-12)
    assert clean.removed_outliers[WeatherVariable.PRECIPITATION].tolist() == [30.0]


def test_dry_hours_do_not_move_the_outlier_bound(serve, tmp_path):
    wet = [0.1, 0.2, 0.4, 0.8, 1.6, 30.0]
    few_dry = preprocessing.clean_record(load_tiny(serve, tmp_path, [0.0, *wet]), 2.0)
    many_dry = preprocessing.clean_record(load_tiny(serve, tmp_path, [0.0] * 20 + wet), 2.0)

    assert many_dry.outlier_bound_mm == few_dry.outlier_bound_mm


def test_an_hour_exactly_at_the_outlier_bound_is_kept(serve, tmp_path):
    # Q1 = 2, Q3 = 4, so a multiplier of 0.5 puts the bound on the largest hour.
    raw = load_tiny(serve, tmp_path, [0.0, 1.0, 2.0, 3.0, 4.0, 5.0])

    clean = preprocessing.clean_record(raw, 0.5)

    assert clean.outlier_bound_mm == 5.0
    assert clean.removed_outliers.empty
    assert clean.precipitation.max() == 5.0


def test_cleaning_keeps_every_weather_variable_of_the_analysed_hours(serve, tmp_path):
    raw = load_tiny(serve, tmp_path, [0.0, 0.4, np.nan, 0.2])

    clean = preprocessing.clean_record(raw, 29.0)

    assert clean.hourly.columns.equals(raw.hourly.columns)
    assert clean.hourly[WeatherVariable.TEMPERATURE].tolist() == [4.0, 3.0, 1.0]


def test_cleaning_leaves_the_loaded_record_unchanged(serve, tmp_path):
    raw = load_tiny(serve, tmp_path, [0.0, 0.4, np.nan, 90.0, 0.2, 0.3])
    before = raw.hourly.copy()

    preprocessing.clean_record(raw, 1.0)

    pd.testing.assert_frame_equal(raw.hourly, before)


def test_cleaning_needs_a_wet_hour(serve, tmp_path):
    raw = load_tiny(serve, tmp_path, [0.0, 0.0, np.nan])

    with pytest.raises(ValueError, match="no wet hours"):
        preprocessing.clean_record(raw, 29.0)


def test_the_published_bound_removes_only_the_synthetic_storm(loaded):
    _, raw = loaded

    clean = preprocessing.clean_record(raw, 29.0)

    assert clean.removed_outliers[WeatherVariable.PRECIPITATION].tolist() == [60.0]
    assert len(clean.hourly) == raw.precipitation.notna().sum() - 1
