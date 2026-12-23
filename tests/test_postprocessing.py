"""Saving stage tables, trained models, the experiment parameters, run summary and metadata."""

import copy
import logging
import math
import sys
from datetime import datetime, timedelta
from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd
import pytest
import yaml
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import postprocessing
from helpers.analysis import neural_networks
from helpers.definitions import config

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = ROOT / "data/inputs/config/config.yaml"


# --- tables -------------------------------------------------------------------------------------


def test_tables_are_written_under_new_stage_folders(tmp_path):
    postprocessing.save_data(
        {"04_sigma_classification/nested/table.csv": pd.DataFrame({"x": [1.0]})}, tmp_path
    )

    assert (tmp_path / "04_sigma_classification/nested/table.csv").is_file()


def test_a_table_without_rows_is_written_as_its_header(tmp_path):
    empty = pd.DataFrame(
        {"time": pd.to_datetime([]), "precipitation_mm": pd.Series([], dtype=float)}
    )

    postprocessing.save_data({"01_input_record/02_removed_outliers.csv": empty}, tmp_path)

    text = (tmp_path / "01_input_record/02_removed_outliers.csv").read_text(encoding="utf-8")
    assert text.splitlines() == ["time,precipitation_mm"]


def test_a_table_without_rows_is_logged_as_header_only(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="postprocessing"):
        postprocessing.save_data({"stage/01_empty.csv": pd.DataFrame(columns=["time"])}, tmp_path)

    assert ("postprocessing", "Saved 01_empty.csv to stage with no rows, header only") in [
        (record.name, record.getMessage()) for record in caplog.records
    ]


def test_missing_values_are_written_as_empty_cells(tmp_path):
    table = pd.DataFrame(
        {
            "variable": ["humidex", "wind_chill"],
            "humidex": [1.0, np.nan],
            "label": ["strong", None],
        }
    )

    postprocessing.save_data({"missing.csv": table}, tmp_path)

    lines = (tmp_path / "missing.csv").read_text(encoding="utf-8").splitlines()
    assert lines == ["variable,humidex,label", "humidex,1.0,strong", "wind_chill,,"]


def test_floats_round_trip_exactly(tmp_path):
    values = [0.1 + 0.2, 1 / 3, 1e-300, 2.0763494316117454e-14]

    postprocessing.save_data({"values.csv": pd.DataFrame({"value": values})}, tmp_path)

    saved = pd.read_csv(tmp_path / "values.csv", float_precision="round_trip")
    assert saved["value"].tolist() == values


@pytest.mark.parametrize("value", [math.inf, -math.inf])
def test_infinite_values_are_rejected_before_anything_is_written(tmp_path, value):
    with pytest.raises(ValueError, match="values.csv contains infinite values"):
        postprocessing.save_data({"values.csv": pd.DataFrame({"value": [1.0, value]})}, tmp_path)

    assert not (tmp_path / "values.csv").exists()


def test_times_are_written_as_iso_timestamps(tmp_path):
    table = pd.DataFrame(
        {"time": pd.to_datetime(["2020-03-08 02:00"]), "rainfall_class": ["1 sigma"]}
    )

    postprocessing.save_data({"classes.csv": table}, tmp_path)

    assert (tmp_path / "classes.csv").read_text(encoding="utf-8").splitlines()[1] == (
        "2020-03-08 02:00:00,1 sigma"
    )


# --- models -------------------------------------------------------------------------------------


def test_a_saved_network_reloads_with_its_weights(tmp_path):
    neural_networks.make_deterministic(7)
    model = neural_networks.build_lstm(4)

    postprocessing.save_network(model, tmp_path / "06_lstm")

    reloaded = keras.models.load_model(tmp_path / "06_lstm" / postprocessing.NETWORK_FILE)
    for saved, original in zip(reloaded.get_weights(), model.get_weights(), strict=True):
        np.testing.assert_array_equal(saved, original)


def test_a_saved_forest_reloads_with_its_predictions(tmp_path):
    rng = np.random.default_rng(3)
    inputs, targets = rng.integers(0, 4, (60, 4)), rng.integers(0, 4, 60)
    forest = RandomForestClassifier(n_estimators=3, random_state=0).fit(inputs, targets)

    postprocessing.save_random_forest(forest, tmp_path / "08_random_forest")

    reloaded = joblib.load(tmp_path / "08_random_forest" / postprocessing.FOREST_FILE)
    np.testing.assert_array_equal(reloaded.predict(inputs), forest.predict(inputs))


# --- run metadata -------------------------------------------------------------------------------


def startup_metadata(elapsed: timedelta) -> dict:
    """Metadata as collected at startup, for a run that started `elapsed` ago."""
    started = datetime.now().astimezone() - elapsed
    return {
        "experiment_id": "1a2b",
        "execution_start_time": started.isoformat(),
        "status": "running",
        "git_commit": "0123456789abcdef",
        "source_sha256": {"src/workflow.py": "0" * 64},
    }


def saved_metadata(save_dir: Path) -> dict:
    return yaml.safe_load((save_dir / "00_run_metadata.yaml").read_text(encoding="utf-8"))


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (None, "completed"),
        (RuntimeError("training failed"), "failed"),
        (KeyboardInterrupt(), "interrupted"),
    ],
)
def test_run_status_follows_how_the_run_ended(tmp_path, error, status):
    postprocessing.save_run_metadata(tmp_path, startup_metadata(timedelta(minutes=1)), error)

    assert saved_metadata(tmp_path)["status"] == status


def test_a_failed_run_records_the_error(tmp_path):
    error = RuntimeError("training failed")

    postprocessing.save_run_metadata(tmp_path, startup_metadata(timedelta(minutes=1)), error)

    saved = saved_metadata(tmp_path)
    assert (saved["error_type"], saved["error_message"]) == ("RuntimeError", "training failed")


def test_a_completed_run_records_no_error(tmp_path):
    postprocessing.save_run_metadata(tmp_path, startup_metadata(timedelta(minutes=1)), None)

    assert {"error_type", "error_message"}.isdisjoint(saved_metadata(tmp_path))


def test_run_duration_is_in_minutes_rounded_to_two_decimals(tmp_path):
    postprocessing.save_run_metadata(tmp_path, startup_metadata(timedelta(seconds=100)), None)

    assert saved_metadata(tmp_path)["execution_duration_min"] == 1.67


def test_final_metadata_is_the_metadata_returned(tmp_path):
    completed = postprocessing.save_run_metadata(
        tmp_path, startup_metadata(timedelta(minutes=1)), None
    )

    assert saved_metadata(tmp_path) == completed


def test_final_metadata_keeps_the_startup_values(tmp_path):
    startup = startup_metadata(timedelta(minutes=1))

    postprocessing.save_run_metadata(tmp_path, startup, RuntimeError("training failed"))

    saved = saved_metadata(tmp_path)
    assert {key: saved[key] for key in startup if key != "status"} == {
        key: value for key, value in startup.items() if key != "status"
    }


def test_final_metadata_does_not_change_the_startup_metadata(tmp_path):
    startup = startup_metadata(timedelta(minutes=1))
    original = copy.deepcopy(startup)

    postprocessing.save_run_metadata(tmp_path, startup, RuntimeError("training failed"))

    assert startup == original


def test_metadata_with_an_undefined_value_is_rejected(tmp_path):
    startup = startup_metadata(timedelta(minutes=1)) | {
        "data_sources": {"utc_offset_hours": math.nan}
    }

    with pytest.raises(ValueError, match="non-finite"):
        postprocessing.save_run_metadata(tmp_path, startup, None)
    assert not (tmp_path / "00_run_metadata.yaml").exists()


# --- run summary --------------------------------------------------------------------------------


def saved_summary_text(save_dir: Path) -> str:
    return (save_dir / "00_run_summary.yaml").read_text(encoding="utf-8")


def test_run_summary_saves_numpy_scalars_as_plain_yaml(tmp_path):
    summary = {
        "outlier_bound_mm": np.float64(33.2),
        "removed_outliers": np.int64(2),
        "limits_mm": (np.float64(3.1), 5.0),
        "hours": {"No-Rainfall": np.int64(80485)},
    }

    postprocessing.save_run_summary(tmp_path, summary)

    text = saved_summary_text(tmp_path)
    assert "!!python" not in text
    assert yaml.safe_load(text) == {
        "outlier_bound_mm": 33.2,
        "removed_outliers": 2,
        "limits_mm": [3.1, 5.0],
        "hours": {"No-Rainfall": 80485},
    }


def test_run_summary_keeps_the_order_of_its_sections(tmp_path):
    postprocessing.save_run_summary(tmp_path, {"sigma_classification": 1, "input_record": 2})

    assert saved_summary_text(tmp_path).splitlines() == [
        "sigma_classification: 1",
        "input_record: 2",
    ]


@pytest.mark.parametrize("value", [math.nan, math.inf, -math.inf, np.float64("nan")])
def test_run_summary_rejects_non_finite_values(tmp_path, value):
    with pytest.raises(ValueError, match="non-finite"):
        postprocessing.save_run_summary(tmp_path, {"weather_dependence": {"rho": value}})


def test_run_summary_saves_a_disabled_model_as_null(tmp_path):
    postprocessing.save_run_summary(tmp_path, {"cnn": None})

    text = saved_summary_text(tmp_path)
    assert text.strip() == "cnn: null"
    assert yaml.safe_load(text) == {"cnn": None}


def test_a_rejected_summary_leaves_no_record_behind(tmp_path):
    with pytest.raises(ValueError, match="non-finite"):
        postprocessing.save_run_summary(tmp_path, {"lstm": {"accuracy": float("nan")}})

    assert not (tmp_path / "00_run_summary.yaml").exists()


def test_experiment_parameters_round_trip_to_the_same_settings(tmp_path):
    settings = config.load(SHIPPED_CONFIG)

    postprocessing.save_experiment_parameters(tmp_path, settings.snapshot)

    saved = yaml.safe_load((tmp_path / "00_experiment_parameters.yaml").read_text(encoding="utf-8"))
    assert config.from_mapping(saved).snapshot == settings.snapshot


def test_a_write_that_stops_halfway_leaves_no_run_metadata(tmp_path, monkeypatch):
    write_text = Path.write_text

    def stop_halfway(path, text, **options):
        write_text(path, text[: len(text) // 2], **options)
        raise KeyboardInterrupt

    monkeypatch.setattr(Path, "write_text", stop_halfway)

    with pytest.raises(KeyboardInterrupt):
        postprocessing.save_run_metadata(tmp_path, startup_metadata(timedelta(minutes=1)), None)
    assert not (tmp_path / "00_run_metadata.yaml").exists()
