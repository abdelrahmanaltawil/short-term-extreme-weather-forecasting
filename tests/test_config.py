"""Configuration validation, strict values, the shipped study, and immutable settings."""

import copy
import math
import re
import sys
from datetime import datetime
from pathlib import Path

import pytest
import yaml
from pydantic import ValidationError

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from helpers.definitions import config
from helpers.definitions.value_domain import WeatherVariable

SHIPPED_CONFIG = Path(__file__).resolve().parents[1] / "data/inputs/config/config.yaml"


def shipped_mapping() -> dict:
    return yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))


def changed(path: tuple[str, ...], value) -> dict:
    """The shipped mapping with the setting at `path` set to `value`."""
    mapping = shipped_mapping()
    *groups, name = path
    target = mapping
    for group in groups:
        target = target[group]
    target[name] = value
    return mapping


def leaf_paths(mapping: dict, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """The path of every setting in a mapping, sections excluded."""
    paths = []
    for key, value in mapping.items():
        if isinstance(value, dict):
            paths.extend(leaf_paths(value, (*prefix, key)))
        else:
            paths.append((*prefix, key))
    return paths


def section_paths(mapping: dict, prefix: tuple[str, ...] = ()) -> list[tuple[str, ...]]:
    """The path of every section in a mapping, the top level included."""
    paths = [prefix]
    for key, value in mapping.items():
        if isinstance(value, dict):
            paths.extend(section_paths(value, (*prefix, key)))
    return paths


def write_config(tmp_path: Path, text: str) -> Path:
    config_path = tmp_path / "config.yaml"
    config_path.write_text(text, encoding="utf-8")
    return config_path


# --- the shipped study --------------------------------------------------------------------------


def test_shipped_data_settings_read_the_published_station_and_period():
    data = config.load(SHIPPED_CONFIG).data

    assert data.climate_id == "6153301"
    assert (data.period.start, data.period.end) == (
        datetime(2013, 12, 10, 16),
        datetime(2025, 3, 7, 0),
    )
    assert data.store_path == Path("../database/ResearchDataStore")


def test_shipped_analysis_settings_reproduce_the_published_framework():
    settings = config.load(SHIPPED_CONFIG)
    forecasting = settings.analysis.forecasting

    assert settings.preprocessing.outlier_iqr_multiplier == 29.0
    assert settings.analysis.weather_dependence.variables == list(WeatherVariable)
    assert settings.analysis.weather_dependence.strong_correlation == 0.4
    assert (forecasting.sequence_length, forecasting.held_out_fraction) == (32, 0.2)
    assert forecasting.random_state == 42
    assert (forecasting.lstm.enabled, forecasting.lstm.epochs, forecasting.lstm.batch_size) == (
        True,
        200,
        25,
    )
    assert (forecasting.cnn.enabled, forecasting.cnn.epochs, forecasting.cnn.batch_size) == (
        True,
        200,
        100,
    )
    assert (forecasting.random_forest.enabled, forecasting.random_forest.n_estimators) == (
        True,
        100,
    )


def test_the_shipped_study_also_trains_the_multivariate_lstm():
    assert config.load(SHIPPED_CONFIG).analysis.forecasting.multivariate_lstm.enabled is True


def test_the_multivariate_lstm_has_no_training_settings_of_its_own():
    # It trains with the lstm section's epochs and batch size.
    mapping = changed(("analysis", "forecasting", "multivariate_lstm", "epochs"), 200)

    with pytest.raises(
        ValidationError, match=r"multivariate_lstm\.epochs\n  Extra inputs are not permitted"
    ):
        config.from_mapping(mapping)


def test_path_settings_are_paths():
    settings = config.load(SHIPPED_CONFIG)

    assert isinstance(settings.data.store_path, Path)
    assert settings.postprocessing.save_path == Path("data/results")


# --- the file -----------------------------------------------------------------------------------


@pytest.mark.parametrize("source_text", ["", "42\n", "- item\n"])
def test_non_mapping_yaml_is_rejected(tmp_path, source_text):
    with pytest.raises(ValueError, match="Configuration must be a YAML mapping"):
        config.load(write_config(tmp_path, source_text))


def test_repeated_keys_are_rejected_with_their_location(tmp_path):
    text = SHIPPED_CONFIG.read_text(encoding="utf-8")
    repeated = text.replace(
        "  outlier_iqr_multiplier: 29.0",
        "  outlier_iqr_multiplier: 29.0\n  outlier_iqr_multiplier: 3.0",
    )

    with pytest.raises(
        ValueError, match=r"Repeated configuration keys \['outlier_iqr_multiplier'\].*line"
    ):
        config.load(write_config(tmp_path, repeated))


def test_a_repeated_section_is_rejected_instead_of_replacing_the_first(tmp_path):
    text = SHIPPED_CONFIG.read_text(encoding="utf-8") + "postprocessing:\n  save_path: elsewhere\n"

    with pytest.raises(ValueError, match=r"Repeated configuration keys \['postprocessing'\]"):
        config.load(write_config(tmp_path, text))


def test_a_missing_file_names_the_directory_relative_paths_start_from(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)

    with pytest.raises(FileNotFoundError, match=re.escape(f"relative paths start at {tmp_path}")):
        config.load("data/inputs/config/config.yaml")


def test_loaded_settings_remember_their_file_and_mappings_have_none():
    assert config.load(SHIPPED_CONFIG).config_path == SHIPPED_CONFIG
    assert config.from_mapping(shipped_mapping()).config_path is None


# --- every setting is required and nothing else is accepted ------------------------------------


@pytest.mark.parametrize("path", leaf_paths(shipped_mapping()), ids=".".join)
def test_every_setting_is_required(path):
    mapping = shipped_mapping()
    *groups, name = path
    target = mapping
    for group in groups:
        target = target[group]
    del target[name]

    with pytest.raises(ValidationError, match=name):
        config.from_mapping(mapping)


@pytest.mark.parametrize(
    "groups", section_paths(shipped_mapping()), ids=lambda groups: ".".join(groups) or "top"
)
def test_unknown_keys_are_rejected_in_every_section(groups):
    mapping = shipped_mapping()
    target = mapping
    for group in groups:
        target = target[group]
    target["unknown"] = 1

    with pytest.raises(ValidationError, match="unknown"):
        config.from_mapping(mapping)


@pytest.mark.parametrize(
    ("name", "value"),
    [
        # The monthly CSV files the record was once read from.
        ("raw_data_dir", "data/inputs/raw_data/eccc_climate_hourly/6153301"),
        # The store datasets, which the loader fixes because it is written for them.
        ("sources", {"precipitation": {"dataset_name": "eccc_climate_hourly_observations"}}),
    ],
)
def test_removed_data_settings_are_rejected(name, value):
    with pytest.raises(ValidationError, match=name):
        config.from_mapping(changed(("data", name), value))


# --- strict kinds -------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("preprocessing", "outlier_iqr_multiplier"), True),
        (("preprocessing", "outlier_iqr_multiplier"), "29.0"),
        (("analysis", "weather_dependence", "strong_correlation"), True),
        (("analysis", "forecasting", "sequence_length"), True),
        (("analysis", "forecasting", "sequence_length"), 32.0),
        (("analysis", "forecasting", "sequence_length"), "32"),
        (("analysis", "forecasting", "held_out_fraction"), True),
        (("analysis", "forecasting", "random_state"), True),
        (("analysis", "forecasting", "random_state"), 42.0),
        (("analysis", "forecasting", "lstm", "enabled"), 1),
        (("analysis", "forecasting", "cnn", "enabled"), "yes"),
        (("analysis", "forecasting", "lstm", "epochs"), True),
        (("analysis", "forecasting", "cnn", "batch_size"), 100.0),
        (("analysis", "forecasting", "random_forest", "enabled"), None),
        (("analysis", "forecasting", "random_forest", "n_estimators"), True),
        (("analysis", "forecasting", "multivariate_lstm", "enabled"), 1),
        (("data", "climate_id"), 6153301),
        (("analysis", "weather_dependence", "variables"), "temperature"),
    ],
)
def test_values_of_the_wrong_kind_are_rejected(path, value):
    with pytest.raises(ValidationError, match=re.escape(".".join(path))):
        config.from_mapping(changed(path, value))


@pytest.mark.parametrize(
    "path",
    [
        ("preprocessing", "outlier_iqr_multiplier"),
        ("analysis", "weather_dependence", "strong_correlation"),
        ("analysis", "forecasting", "held_out_fraction"),
    ],
)
@pytest.mark.parametrize("value", [math.nan, math.inf])
def test_non_finite_numbers_are_rejected(path, value):
    with pytest.raises(ValidationError, match=re.escape(".".join(path))):
        config.from_mapping(changed(path, value))


# --- ranges -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("preprocessing", "outlier_iqr_multiplier"), 0.0),
        (("preprocessing", "outlier_iqr_multiplier"), -1.0),
        (("analysis", "weather_dependence", "strong_correlation"), 0.0),
        (("analysis", "weather_dependence", "strong_correlation"), 1.0),
        (("analysis", "forecasting", "sequence_length"), 0),
        (("analysis", "forecasting", "held_out_fraction"), 0.0),
        (("analysis", "forecasting", "held_out_fraction"), 1.0),
        (("analysis", "forecasting", "random_state"), -1),
        (("analysis", "forecasting", "random_state"), 2**32),
        (("analysis", "forecasting", "lstm", "epochs"), 0),
        (("analysis", "forecasting", "lstm", "batch_size"), 0),
        (("analysis", "forecasting", "cnn", "epochs"), 0),
        (("analysis", "forecasting", "cnn", "batch_size"), -100),
        (("analysis", "forecasting", "random_forest", "n_estimators"), 0),
    ],
)
def test_values_outside_their_range_are_rejected(path, value):
    with pytest.raises(ValidationError, match=re.escape(".".join(path))):
        config.from_mapping(changed(path, value))


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("analysis", "weather_dependence", "strong_correlation"), 0.999),
        (("analysis", "forecasting", "held_out_fraction"), 0.001),
        (("analysis", "forecasting", "random_state"), 0),
        (("analysis", "forecasting", "random_state"), 2**32 - 1),
        (("analysis", "forecasting", "sequence_length"), 1),
    ],
)
def test_values_at_the_edges_of_their_range_are_accepted(path, value):
    settings = config.from_mapping(changed(path, value))

    target = settings
    for name in path:
        target = getattr(target, name)
    assert target == value


@pytest.mark.parametrize("climate_id", ["", "61 53301", "6153301a", "6153-301"])
def test_climate_ids_other_than_digits_and_capitals_are_rejected(climate_id):
    with pytest.raises(ValidationError, match="data.climate_id"):
        config.from_mapping(changed(("data", "climate_id"), climate_id))


def test_an_alphanumeric_climate_id_is_accepted():
    assert config.from_mapping(changed(("data", "climate_id"), "702S006")).data.climate_id == (
        "702S006"
    )


# --- paths --------------------------------------------------------------------------------------


@pytest.mark.parametrize("path", [("data", "store_path"), ("postprocessing", "save_path")])
@pytest.mark.parametrize("value", ["", ".", "./"])
def test_paths_must_name_a_folder(path, value):
    with pytest.raises(ValidationError, match="must name a folder"):
        config.from_mapping(changed(path, value))


# --- the period ---------------------------------------------------------------------------------


def period(start: object, end: object) -> dict:
    return changed(("data", "period"), {"start": start, "end": end})


def test_period_hours_are_naive_local_standard_time():
    settings = config.from_mapping(period("2020-01-01 00:00", "2020-02-01 13:00"))

    assert (settings.data.period.start, settings.data.period.end) == (
        datetime(2020, 1, 1, 0),
        datetime(2020, 2, 1, 13),
    )


@pytest.mark.parametrize(
    ("start", "end", "message"),
    [
        ("2020-02-01 00:00", "2020-01-01 00:00", "period.end must be later than period.start"),
        ("2020-01-01 00:00", "2020-01-01 00:00", "period.end must be later than period.start"),
        ("2020-01-01 00:30", "2020-02-01 00:00", "is not a whole hour"),
        ("2020-01-01 00:00:30", "2020-02-01 00:00", "is not a whole hour"),
        ("2020-01-01 00:00+00:00", "2020-02-01 00:00", "without a UTC offset"),
        (1577836800, "2020-02-01 00:00", "write the hour as 'YYYY-MM-DD HH:MM', quoted"),
        ("2020-13-01 00:00", "2020-02-01 00:00", "data.period.start"),
    ],
)
def test_periods_that_are_not_ordered_whole_local_hours_are_rejected(start, end, message):
    with pytest.raises(ValidationError, match=re.escape(message)):
        config.from_mapping(period(start, end))


@pytest.mark.parametrize(
    "start", ["2013-12-10", "2013-12-10 16:00:00"], ids=["date", "date and time with seconds"]
)
def test_an_hour_yaml_reads_as_a_date_is_rejected(tmp_path, start):
    text = SHIPPED_CONFIG.read_text(encoding="utf-8").replace(
        'start: "2013-12-10 16:00"', f"start: {start}"
    )

    with pytest.raises(ValidationError, match="write the hour as 'YYYY-MM-DD HH:MM', quoted"):
        config.load(write_config(tmp_path, text))


def test_an_unquoted_hour_without_seconds_stays_text_and_is_accepted(tmp_path):
    text = SHIPPED_CONFIG.read_text(encoding="utf-8").replace(
        'start: "2013-12-10 16:00"', "start: 2013-12-10 16:00"
    )

    assert config.load(write_config(tmp_path, text)).data.period.start == datetime(2013, 12, 10, 16)


def test_saved_period_is_written_as_it_is_configured():
    settings = config.from_mapping(period("2020-01-01 00:00", "2020-02-01 13:00"))

    assert settings.snapshot["data"]["period"] == {
        "start": "2020-01-01 00:00",
        "end": "2020-02-01 13:00",
    }


# --- weather variables --------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("variables", "message"),
    [
        ([], "at least 2 items"),
        (["temperature"], "at least 2 items"),
        (["temperature", "snow_depth"], "variables"),
        (["temperature", "Temp (°C)"], "variables"),
        (["temperature", "precipitation", "temperature"], "variables must not repeat"),
    ],
)
def test_weather_variables_must_be_two_or_more_distinct_study_variables(variables, message):
    mapping = changed(("analysis", "weather_dependence", "variables"), variables)

    with pytest.raises(ValidationError, match=re.escape(message)):
        config.from_mapping(mapping)


def test_weather_variables_keep_their_configured_order():
    variables = ["wind_speed", "temperature", "precipitation"]

    settings = config.from_mapping(
        changed(("analysis", "weather_dependence", "variables"), variables)
    )

    assert settings.analysis.weather_dependence.variables == [
        WeatherVariable.WIND_SPEED,
        WeatherVariable.TEMPERATURE,
        WeatherVariable.PRECIPITATION,
    ]


# --- saved settings -----------------------------------------------------------------------------


def test_saved_settings_use_plain_values_and_round_trip():
    settings = config.load(SHIPPED_CONFIG)

    saved = yaml.safe_load(yaml.safe_dump(settings.snapshot))

    assert saved["data"]["store_path"] == "../database/ResearchDataStore"
    assert saved["analysis"]["weather_dependence"]["variables"][0] == "temperature"
    assert config.from_mapping(saved).snapshot == settings.snapshot


def test_the_snapshot_is_detached_from_the_settings():
    settings = config.load(SHIPPED_CONFIG)
    snapshot = settings.snapshot
    original = copy.deepcopy(snapshot)

    snapshot["analysis"]["forecasting"]["lstm"]["epochs"] = 1

    assert settings.snapshot == original


def test_settings_are_frozen():
    settings = config.load(SHIPPED_CONFIG)

    with pytest.raises(ValidationError):
        settings.analysis.forecasting.lstm.epochs = 1
    with pytest.raises(ValidationError):
        settings.data.climate_id = "6153302"
