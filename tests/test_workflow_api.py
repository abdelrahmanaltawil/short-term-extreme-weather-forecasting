"""The in-process workflow on the synthetic record: saved records, models and failure handling.

The research store is the fake of `tests/fake_store.py`; the configured store path is never
opened.
"""

import dataclasses
import importlib.metadata
import logging
import sys
from pathlib import Path

import joblib
import keras
import numpy as np
import pandas as pd
import pytest
import research_store
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import workflow
from helpers import run_support, stages
from helpers.analysis import neural_networks
from helpers.analysis.sequence_dataset import Split, build_sequence_dataset
from helpers.analysis.weather_covariates import build_multivariate_dataset
from helpers.definitions import config
from helpers.definitions.value_domain import RainfallClass
from tests.fake_store import (
    OBSERVATIONS,
    PRECIPITATION,
    RAIN,
    SNAPSHOTS,
    STATIONS,
    SYNTHETIC_PERIOD,
    stations,
)

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = ROOT / "data/inputs/config/config.yaml"
RUN_RECORDS = (
    "00_run_logs.log",
    "00_experiment_parameters.yaml",
    "00_run_summary.yaml",
    "00_run_metadata.yaml",
)
STAGE_FOLDERS = [
    "01_input_record",
    "02_record_statistics",
    "03_weather_dependence",
    "04_sigma_classification",
    "05_sequence_dataset",
    "06_lstm",
    "07_cnn",
    "08_random_forest",
    "09_multivariate_lstm",
]
SUMMARY_SECTIONS = [
    "input_record",
    "record_statistics",
    "weather_dependence",
    "sigma_classification",
    "sequence_dataset",
    "lstm",
    "cnn",
    "random_forest",
    "multivariate_lstm",
]
# Loggers whose records label the run log and the console.
RUN_LOG_COMPONENTS = (
    "| workflow ",
    "| workflow.stages ",
    "| workflow.training ",
    "| postprocessing ",
)
MODEL_FOLDERS = {
    "lstm": "06_lstm",
    "cnn": "07_cnn",
    "random_forest": "08_random_forest",
    "multivariate_lstm": "09_multivariate_lstm",
}
SEQUENCE_LENGTH = 8


def small_settings(save_path: str, store_path: str) -> dict:
    """The shipped study on the synthetic record: 8-hour windows, one epoch, five trees."""
    settings = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))
    data = settings["data"]
    data["store_path"] = store_path
    data["period"] = {"start": SYNTHETIC_PERIOD[0], "end": SYNTHETIC_PERIOD[1]}
    forecasting = settings["analysis"]["forecasting"]
    forecasting["sequence_length"] = SEQUENCE_LENGTH
    forecasting["lstm"].update(epochs=1, batch_size=256)
    forecasting["cnn"].update(epochs=1, batch_size=256)
    forecasting["random_forest"]["n_estimators"] = 5
    settings["postprocessing"]["save_path"] = save_path
    return settings


def write_config(path: Path, settings: dict) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(settings), encoding="utf-8")
    return path


def read_yaml(path: Path) -> dict:
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def read_table(run_dir: Path, name: str) -> pd.DataFrame:
    return pd.read_csv(run_dir / name, float_precision="round_trip")


@pytest.fixture
def results_root(tmp_path) -> Path:
    return tmp_path / "results"


@pytest.fixture
def settings(tmp_path, results_root) -> dict:
    return small_settings(str(results_root), str(tmp_path / "store"))


@pytest.fixture
def config_path(tmp_path, settings) -> Path:
    return write_config(tmp_path / "config.yaml", settings)


@pytest.fixture
def store(serve, synthetic):
    return serve(synthetic.store())


@pytest.fixture(scope="module")
def completed(synthetic, tmp_path_factory):
    """One complete run, and the store it read."""
    base = tmp_path_factory.mktemp("completed")
    settings = small_settings(str(base / "results"), str(base / "store"))
    fake = synthetic.store()
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(research_store, "load", fake.load)
        run_dir = workflow.main(write_config(base / "config.yaml", settings))
    return run_dir, fake


@pytest.fixture(scope="module")
def completed_run(completed) -> Path:
    run_dir, _ = completed
    return run_dir


# --- a completed run ----------------------------------------------------------------------------


def test_run_folder_holds_run_records_and_every_stage(completed_run):
    assert completed_run.parent.name == "results"
    assert completed_run.name.startswith("Extreme rainfall forecasting -- ")
    for record in RUN_RECORDS:
        assert (completed_run / record).stat().st_size > 0
    assert sorted(p.name for p in completed_run.iterdir() if p.is_dir()) == STAGE_FOLDERS


def test_metadata_records_a_completed_run_and_its_provenance(completed_run):
    metadata = read_yaml(completed_run / "00_run_metadata.yaml")

    assert metadata["status"] == "completed"
    assert metadata["experiment_id"] == completed_run.name.split(" -- ")[-1]
    assert metadata["python_version"] == sys.version
    assert metadata["execution_duration_min"] >= 0
    assert {"src/workflow.py", "scripts/verify_paper.py"} <= set(metadata["source_sha256"])


def test_metadata_records_the_research_store_code_that_read_the_record(completed_run):
    metadata = read_yaml(completed_run / "00_run_metadata.yaml")

    assert metadata["package_versions"]["research-data-store"] == (
        importlib.metadata.version("research-data-store")
    )
    assert metadata["research_store_commit"] == (
        run_support.get_git_revision_hash(run_support.STORE_PACKAGE)
    )


def test_metadata_names_the_store_snapshots_the_record_was_read_from(completed_run):
    metadata = read_yaml(completed_run / "00_run_metadata.yaml")

    assert metadata["data_sources"] == {
        "observations": {"dataset_name": OBSERVATIONS, "snapshot_id": SNAPSHOTS[OBSERVATIONS]},
        "precipitation": {"dataset_name": PRECIPITATION, "snapshot_id": SNAPSHOTS[PRECIPITATION]},
        "climate_stations": {"dataset_name": STATIONS, "snapshot_id": SNAPSHOTS[STATIONS]},
        "timezone_name": "America/Toronto",
        "utc_offset_hours": -5.0,
    }


def test_the_record_was_read_once_from_the_configured_store(completed, completed_run):
    _, fake = completed
    configured = read_yaml(completed_run / "00_experiment_parameters.yaml")["data"]["store_path"]

    assert [request.dataset for request in fake.requests] == [STATIONS, OBSERVATIONS, PRECIPITATION]
    assert {request.store for request in fake.requests} == {Path(configured)}


def test_summary_has_every_stage_in_order(completed_run):
    summary = read_yaml(completed_run / "00_run_summary.yaml")

    assert list(summary) == SUMMARY_SECTIONS


def test_summary_counts_the_synthetic_record(completed_run, synthetic):
    precipitation = synthetic.precipitation.reindex(synthetic.period_hours())

    record = read_yaml(completed_run / "00_run_summary.yaml")["input_record"]

    assert record["raw_hours"] == len(precipitation)
    assert record["observed_hours"] == precipitation.notna().sum()
    assert record["wet_hours"] == (precipitation > 0).sum()
    assert record["removed_outliers"] == 1


def test_saved_parameters_round_trip_to_the_settings_used(completed_run):
    saved = read_yaml(completed_run / "00_experiment_parameters.yaml")

    assert config.from_mapping(saved).snapshot == saved
    assert saved["analysis"]["forecasting"]["lstm"]["epochs"] == 1


def test_run_log_labels_each_component_and_names_every_snapshot(completed_run):
    log = (completed_run / "00_run_logs.log").read_text(encoding="utf-8")

    assert all(component in log for component in RUN_LOG_COMPONENTS)
    assert all(snapshot in log for snapshot in SNAPSHOTS.values())
    assert "Experiment completed in" in log


def test_every_trained_model_is_saved_in_its_stage_folder(completed_run):
    assert (completed_run / "06_lstm/model.keras").is_file()
    assert (completed_run / "07_cnn/model.keras").is_file()
    assert (completed_run / "08_random_forest/model.joblib").is_file()
    assert (completed_run / "09_multivariate_lstm/model.keras").is_file()


@pytest.fixture(scope="module")
def saved_sequences(completed_run):
    """The windows rebuilt from the saved hourly classes and settings."""
    table = read_table(completed_run, "04_sigma_classification/02_hourly_classes.csv")
    classes = pd.Series(
        table["rainfall_class"].map(RainfallClass).to_numpy(), index=pd.to_datetime(table["time"])
    )
    forecasting = config.from_mapping(
        read_yaml(completed_run / "00_experiment_parameters.yaml")
    ).analysis.forecasting
    return build_sequence_dataset(
        classes, forecasting.sequence_length, forecasting.held_out_fraction
    )


@pytest.fixture(scope="module")
def saved_test_windows(saved_sequences):
    """The test windows rebuilt from the saved hourly classes and settings."""
    return saved_sequences.test


def test_the_saved_forest_reproduces_the_saved_predictions(completed_run, saved_test_windows):
    forest = joblib.load(completed_run / "08_random_forest/model.joblib")
    predictions = read_table(completed_run, "08_random_forest/02_test_predictions.csv")

    predicted = forest.predict(saved_test_windows.inputs)

    assert predictions["predicted"].tolist() == [str(RainfallClass.from_code(c)) for c in predicted]


@pytest.mark.parametrize("folder", ["06_lstm", "07_cnn"])
def test_a_saved_network_reproduces_the_saved_probabilities(
    completed_run, saved_test_windows, folder
):
    network = keras.models.load_model(completed_run / folder / "model.keras")
    predictions = read_table(completed_run, f"{folder}/02_test_predictions.csv")
    columns = list(stages.PROBABILITY_COLUMNS.values())
    codes = [rainfall_class.code for rainfall_class in stages.PROBABILITY_COLUMNS]

    probabilities = network.predict(saved_test_windows.inputs, verbose=0)

    saved = predictions[columns].to_numpy(dtype=np.float32)
    np.testing.assert_array_equal(saved, probabilities[:, codes])


def test_the_saved_multivariate_network_reproduces_the_saved_probabilities(
    completed_run, saved_sequences
):
    folder = "09_multivariate_lstm"
    table = read_table(completed_run, f"{folder}/07_hourly_covariates.csv")
    hourly = table.drop(columns="time").set_index(
        pd.DatetimeIndex(pd.to_datetime(table["time"]), name="time")
    )
    network = keras.models.load_model(completed_run / folder / "model.keras")
    predictions = read_table(completed_run, f"{folder}/02_test_predictions.csv")
    columns = list(stages.PROBABILITY_COLUMNS.values())
    codes = [rainfall_class.code for rainfall_class in stages.PROBABILITY_COLUMNS]

    dataset = build_multivariate_dataset(hourly, saved_sequences)
    probabilities = neural_networks.predict_multivariate_probabilities(network, dataset, Split.TEST)

    scaling = read_table(completed_run, f"{folder}/05_covariate_scaling.csv")
    assert [dataclasses.astuple(scale) for scale in dataset.scales] == list(
        scaling.itertuples(index=False, name=None)
    )
    saved = predictions[columns].to_numpy(dtype=np.float32)
    np.testing.assert_array_equal(saved, probabilities[:, codes])


def test_undefined_correlations_are_saved_as_empty_cells(completed_run):
    table = read_table(completed_run, "03_weather_dependence/01_spearman_correlation.csv")

    correlation = table.set_index("variable")

    assert np.isnan(correlation.loc["humidex", "wind_chill"])
    assert correlation.loc["temperature", "temperature"] == 1.0


def test_wet_hour_table_holds_the_values_of_every_correlated_hour(completed_run):
    values = read_table(completed_run, "03_weather_dependence/04_wet_hour_variables.csv")
    summary = read_yaml(completed_run / "00_run_summary.yaml")["weather_dependence"]

    assert list(values.columns) == ["time", *summary["variables"]]
    assert len(values) == summary["rows"]
    assert summary["dropped_variables"] == {"visibility": "all missing"}


def test_class_weights_are_saved_for_every_class(completed_run):
    weights = read_table(completed_run, "05_sequence_dataset/02_class_weights.csv")

    assert weights["rainfall_class"].tolist() == [str(c) for c in RainfallClass]
    assert (weights["train_samples"] > 0).all()


# --- choices and failures -----------------------------------------------------------------------


@pytest.mark.parametrize("model", list(MODEL_FOLDERS))
def test_a_disabled_model_is_neither_trained_nor_reported(store, tmp_path, settings, model):
    settings["analysis"]["forecasting"][model]["enabled"] = False

    run_dir = workflow.main(write_config(tmp_path / "config.yaml", settings))

    assert not (run_dir / MODEL_FOLDERS[model]).exists()
    assert read_yaml(run_dir / "00_run_summary.yaml")[model] is None
    others = [folder for name, folder in MODEL_FOLDERS.items() if name != model]
    assert all((run_dir / folder).is_dir() for folder in others)


def without_models(settings: dict) -> dict:
    for model in MODEL_FOLDERS:
        settings["analysis"]["forecasting"][model]["enabled"] = False
    return settings


def test_the_multivariate_lstm_leaves_every_earlier_output_unchanged(
    completed_run, store, tmp_path, settings
):
    settings["analysis"]["forecasting"]["multivariate_lstm"]["enabled"] = False

    run_dir = workflow.main(write_config(tmp_path / "config.yaml", settings))

    for folder in STAGE_FOLDERS[:-1]:
        tables = sorted(path.name for path in (completed_run / folder).glob("*.csv"))
        assert tables == sorted(path.name for path in (run_dir / folder).glob("*.csv"))
        for table in tables:
            assert (run_dir / folder / table).read_bytes() == (
                completed_run / folder / table
            ).read_bytes(), f"{folder}/{table}"
    with_stage, without_stage = (
        read_yaml(run / "00_run_summary.yaml") for run in (completed_run, run_dir)
    )
    assert {section: without_stage[section] for section in SUMMARY_SECTIONS[:-1]} == {
        section: with_stage[section] for section in SUMMARY_SECTIONS[:-1]
    }
    # The .keras archives record when they were saved, so the weights are compared instead.
    for folder in ("06_lstm", "07_cnn"):
        weights = [
            keras.models.load_model(run / folder / "model.keras").get_weights()
            for run in (completed_run, run_dir)
        ]
        assert all(np.array_equal(a, b) for a, b in zip(*weights, strict=True)), folder
    assert (run_dir / "08_random_forest/model.joblib").read_bytes() == (
        completed_run / "08_random_forest/model.joblib"
    ).read_bytes()
    assert not (run_dir / "09_multivariate_lstm").exists()
    assert without_stage["multivariate_lstm"] is None


def test_the_multivariate_lstm_trains_with_the_lstm_schedule(store, tmp_path, settings):
    forecasting = without_models(settings)["analysis"]["forecasting"]
    forecasting["lstm"].update(epochs=2, batch_size=128)  # unlike the CNN's 1 and 256
    forecasting["multivariate_lstm"]["enabled"] = True

    run_dir = workflow.main(write_config(tmp_path / "config.yaml", settings))

    summary = read_yaml(run_dir / "00_run_summary.yaml")
    assert (summary["lstm"], summary["multivariate_lstm"]["epochs"]) == (None, 2)
    log = (run_dir / "00_run_logs.log").read_text(encoding="utf-8")
    assert "Training the multivariate LSTM: 2 epochs, batch size 128" in log


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("analysis", "forecasting", "lstm", "epochs"), 0, "analysis.forecasting.lstm.epochs"),
        (("data", "period", "end"), "2020-01-01 00:00", "period.end must be later"),
        (("preprocessing", "outlier_iqr_multiplier"), True, "outlier_iqr_multiplier"),
    ],
)
def test_invalid_settings_are_rejected_before_creating_a_run(
    store, tmp_path, results_root, settings, path, value, message
):
    *groups, name = path
    target = settings
    for group in groups:
        target = target[group]
    target[name] = value

    with pytest.raises(ValueError, match=message):
        workflow.main(write_config(tmp_path / "config.yaml", settings))

    assert not results_root.exists()
    assert store.requests == []


def flag_every_total_missing(fake):
    """HLY01 still has its rows, but every total is flagged missing."""
    fake.precipitation[RAIN] = np.nan


def revise_one_value(fake):
    """Revise the climate-hourly precipitation of one wet hour that HLY01 also observed."""
    # HLY01 files the hour labelled H as the interval starting where ECCC's hour H ends.
    hly01_hours = fake.precipitation.dropna(subset=[RAIN])["time_start"]
    rows = fake.observations
    both = rows[(rows[RAIN] > 0) & rows["time_end"].isin(hly01_hours)]
    rows.loc[both.index[len(both) // 2], RAIN] += 0.1


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (lambda fake: setattr(fake, "stations", stations(["America/Toronto"] * 2)), "has 2 rows"),
        (lambda fake: setattr(fake, "stations", stations([None])), "has no timezone"),
        (revise_one_value, "report different precipitation in 1 of the"),
        (flag_every_total_missing, f"{PRECIPITATION} has no observed precipitation"),
        (
            lambda fake: setattr(fake, "precipitation", fake.precipitation.iloc[:0]),
            f"holds no {PRECIPITATION} for climate station",
        ),
    ],
    ids=["two inventory rows", "no timezone", "revised value", "no precipitation", "not ingested"],
)
def test_invalid_data_is_rejected_before_creating_a_run(
    serve, synthetic, config_path, results_root, change, message
):
    fake = synthetic.store()
    change(fake)
    serve(fake)

    with pytest.raises(ValueError, match=message):
        workflow.main(config_path)

    assert not results_root.exists()


def test_a_store_that_does_not_exist_is_reported_before_creating_a_run(config_path, results_root):
    with pytest.raises(FileNotFoundError, match="Store catalogue does not exist"):
        workflow.main(config_path)

    assert not results_root.exists()


def test_saved_parameters_are_the_ones_loaded_even_if_the_file_changes(
    store, tmp_path, settings, monkeypatch
):
    config_path = write_config(tmp_path / "config.yaml", without_models(settings))
    loaded = read_yaml(config_path)
    original_load = workflow.config.load

    def load_then_change_source(path):
        settings = original_load(path)
        Path(path).write_text("changed_after_loading: true\n", encoding="utf-8")
        return settings

    monkeypatch.setattr(workflow.config, "load", load_then_change_source)

    run_dir = workflow.main(config_path)

    assert read_yaml(run_dir / "00_experiment_parameters.yaml") == (
        config.from_mapping(loaded).snapshot
    )


@pytest.mark.parametrize(
    ("error_type", "status"), [(RuntimeError, "failed"), (KeyboardInterrupt, "interrupted")]
)
def test_a_late_failure_keeps_the_completed_stages_and_the_model_already_trained(
    store, config_path, results_root, monkeypatch, error_type, status
):
    failure = error_type("Synthetic CNN failure")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(workflow.stages, "train_cnn", fail)

    with pytest.raises(error_type) as raised:
        workflow.main(config_path)

    assert raised.value is failure
    (run_dir,) = results_root.iterdir()
    assert (run_dir / "05_sequence_dataset/02_class_weights.csv").is_file()
    assert (run_dir / "06_lstm/04_classification_report.csv").is_file()
    assert (run_dir / "06_lstm/model.keras").is_file()
    assert not (run_dir / "07_cnn").exists()
    assert not (run_dir / "08_random_forest").exists()
    assert not (run_dir / "09_multivariate_lstm").exists()
    assert not (run_dir / "00_run_summary.yaml").exists()
    metadata = read_yaml(run_dir / "00_run_metadata.yaml")
    assert (metadata["status"], metadata["error_type"]) == (status, error_type.__name__)
    assert metadata["error_message"] == str(failure)
    assert metadata["data_sources"]["precipitation"]["snapshot_id"] == SNAPSHOTS[PRECIPITATION]
    assert logging.getLogger("workflow").handlers == []


def test_a_multivariate_failure_keeps_every_earlier_stage_and_the_covariate_tables(
    store, config_path, results_root, monkeypatch
):
    failure = RuntimeError("Synthetic multivariate LSTM failure")

    def fail(*args, **kwargs):
        raise failure

    monkeypatch.setattr(workflow.stages, "train_multivariate_lstm", fail)

    with pytest.raises(RuntimeError) as raised:
        workflow.main(config_path)

    assert raised.value is failure
    (run_dir,) = results_root.iterdir()
    assert (run_dir / "08_random_forest/model.joblib").is_file()
    for table in ("05_covariate_scaling", "06_imputed_covariates", "07_hourly_covariates"):
        assert (run_dir / f"09_multivariate_lstm/{table}.csv").is_file()
    assert not (run_dir / "09_multivariate_lstm/model.keras").exists()
    assert not (run_dir / "00_run_summary.yaml").exists()
    assert read_yaml(run_dir / "00_run_metadata.yaml")["status"] == "failed"


def test_an_interruption_keeps_the_tables_of_the_stages_before_it(
    store, config_path, results_root, monkeypatch
):
    def interrupt(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(workflow.stages, "classify_hours", interrupt)

    with pytest.raises(KeyboardInterrupt):
        workflow.main(config_path)

    (run_dir,) = results_root.iterdir()
    assert (run_dir / "03_weather_dependence/04_wet_hour_variables.csv").is_file()
    assert not (run_dir / "04_sigma_classification").exists()
    assert read_yaml(run_dir / "00_run_metadata.yaml")["status"] == "interrupted"


def test_a_table_saving_failure_after_a_stage_failure_preserves_the_stage_error(
    store, config_path, results_root, monkeypatch
):
    stage_failure = RuntimeError("Original stage failure")

    def fail_stage(*args, **kwargs):
        raise stage_failure

    def fail_saving(*args, **kwargs):
        raise OSError("Results disk is full")

    monkeypatch.setattr(workflow.stages, "classify_hours", fail_stage)
    monkeypatch.setattr(workflow.postprocessing, "save_data", fail_saving)

    with pytest.raises(RuntimeError) as raised:
        workflow.main(config_path)

    assert raised.value is stage_failure
    (run_dir,) = results_root.iterdir()
    assert read_yaml(run_dir / "00_run_metadata.yaml")["status"] == "failed"


@pytest.mark.parametrize(
    ("error_type", "status"), [(OSError, "failed"), (KeyboardInterrupt, "interrupted")]
)
def test_provenance_failure_is_recorded(
    store, config_path, results_root, monkeypatch, error_type, status
):
    failure = error_type("Provenance collection interrupted")

    def fail(*args):
        raise failure

    monkeypatch.setattr(workflow.run_support, "collect_run_metadata", fail)

    with pytest.raises(error_type) as raised:
        workflow.main(config_path)

    assert raised.value is failure
    (run_dir,) = results_root.iterdir()
    assert (run_dir / "00_experiment_parameters.yaml").is_file()
    metadata = read_yaml(run_dir / "00_run_metadata.yaml")
    assert metadata["experiment_id"] == run_dir.name.split(" -- ")[-1]
    assert metadata["execution_start_time"]
    assert (metadata["status"], metadata["error_message"]) == (status, str(failure))
    assert logging.getLogger("workflow").handlers == []


def test_metadata_failure_preserves_the_original_error(store, config_path, monkeypatch):
    stage_failure = RuntimeError("Original stage failure")

    def fail_stage(*args, **kwargs):
        raise stage_failure

    def fail_metadata(*args):
        raise OSError("Metadata destination is unavailable")

    monkeypatch.setattr(workflow.stages, "describe_record", fail_stage)
    monkeypatch.setattr(workflow.postprocessing, "save_run_metadata", fail_metadata)

    with pytest.raises(RuntimeError) as raised:
        workflow.main(config_path)

    assert raised.value is stage_failure
    assert logging.getLogger("workflow").handlers == []


def test_metadata_failure_after_success_is_raised(
    store, tmp_path, settings, results_root, monkeypatch
):
    metadata_failure = OSError("Metadata destination is unavailable")

    def fail_metadata(*args):
        raise metadata_failure

    monkeypatch.setattr(workflow.postprocessing, "save_run_metadata", fail_metadata)

    with pytest.raises(OSError) as raised:
        workflow.main(write_config(tmp_path / "config.yaml", without_models(settings)))

    assert raised.value is metadata_failure
    (run_dir,) = results_root.iterdir()
    assert (run_dir / "00_run_summary.yaml").is_file()
    assert (run_dir / "05_sequence_dataset/01_split_sizes.csv").is_file()
    assert logging.getLogger("workflow").handlers == []
