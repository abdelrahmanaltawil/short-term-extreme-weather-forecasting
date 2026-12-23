"""Run the extreme rainfall forecasting study and preserve its outputs and provenance.

Configuration: data/inputs/config/config.yaml. Run with python src/workflow.py from the
repository root. Each stage returns a record; its tables are saved even if a later stage fails,
and each trained model is saved as soon as it is trained.
"""

import dataclasses
import logging
import sys
from datetime import datetime
from pathlib import Path

# Make sibling imports work in scripts, tests and notebooks.
sys.path.insert(0, str(Path(__file__).resolve().parent))

import postprocessing
import preprocessing
from helpers import run_support, stages
from helpers.definitions import config
from helpers.definitions.config import Settings
from helpers.definitions.value_domain import CleanRecord, RawRecord

STUDY_NAME = "Extreme rainfall forecasting"

log = logging.getLogger("workflow")


def run_study(settings: Settings, raw: RawRecord, clean: CleanRecord, save_dir: Path) -> dict:
    """Run the scientific stages in order, save their tables and models, return the summary.

    Args:
        settings: The validated configuration.
        raw: The record as loaded; the dependence stage reads its wet hours before cleaning.
        clean: The analysed hours every other stage reads; the multivariate LSTM also reads
            their weather covariates.
        save_dir: The run directory.
    """
    analysis = settings.analysis
    forecasting = analysis.forecasting
    outputs = stages.record_tables(raw, clean)
    try:
        statistics = stages.describe_record(raw, clean)
        outputs.update(statistics.tables())
        dependence = stages.assess_weather_dependence(raw, analysis.weather_dependence)
        outputs.update(stages.dependence_tables(dependence))
        sigma = stages.classify_hours(clean)
        outputs.update(sigma.tables())
        dataset = stages.prepare_sequences(sigma.classes, forecasting)
        outputs.update(stages.sequence_tables(dataset))
        lstm = cnn = forest = multivariate_lstm = None
        if forecasting.lstm.enabled:
            lstm = stages.train_lstm(dataset, forecasting.lstm, forecasting.random_state)
            outputs.update(lstm.tables())
            postprocessing.save_network(lstm.model, save_dir / lstm.folder)
        if forecasting.cnn.enabled:
            cnn = stages.train_cnn(dataset, forecasting.cnn, forecasting.random_state)
            outputs.update(cnn.tables())
            postprocessing.save_network(cnn.model, save_dir / cnn.folder)
        if forecasting.random_forest.enabled:
            forest = stages.fit_random_forest(
                dataset, forecasting.random_forest, forecasting.random_state
            )
            outputs.update(forest.tables())
            postprocessing.save_random_forest(forest.model, save_dir / stages.FOREST_FOLDER)
        if forecasting.multivariate_lstm.enabled:
            multivariate_dataset = stages.prepare_multivariate_dataset(clean, dataset)
            outputs.update(stages.multivariate_dataset_tables(multivariate_dataset))
            multivariate_lstm = stages.train_multivariate_lstm(
                multivariate_dataset, forecasting.lstm, forecasting.random_state
            )
            outputs.update(multivariate_lstm.tables())
            postprocessing.save_network(
                multivariate_lstm.model, save_dir / multivariate_lstm.folder
            )
    except BaseException:
        try:
            postprocessing.save_data(outputs, save_dir)
        except Exception:
            log.exception(
                "Could not save the completed stage tables; preserving the analysis error."
            )
        raise
    postprocessing.save_data(outputs, save_dir)
    return {
        "input_record": stages.record_summary(raw, clean),
        "record_statistics": statistics.summary(),
        "weather_dependence": stages.dependence_summary(dependence),
        "sigma_classification": sigma.summary(),
        "sequence_dataset": stages.sequence_summary(dataset),
        "lstm": lstm.summary() if lstm else None,
        "cnn": cnn.summary() if cnn else None,
        "random_forest": forest.summary() if forest else None,
        "multivariate_lstm": multivariate_lstm.summary() if multivariate_lstm else None,
    }


def main(config_path: str | Path = "data/inputs/config/config.yaml") -> Path:
    """Run the configured study and return its results directory.

    Relative paths are relative to the working directory. Invalid settings or an unreadable
    record stop the run before a results directory exists. The run metadata names the
    store snapshots the record was read from.
    """
    settings = config.load(config_path)
    raw = preprocessing.load_record(settings.data)
    clean = preprocessing.clean_record(raw, settings.preprocessing.outlier_iqr_multiplier)
    save_dir = run_support.create_save_dir(Path(settings.postprocessing.save_path), STUDY_NAME)
    # Enough to record a failure that happens while collecting provenance itself.
    metadata: dict[str, object] = {
        "experiment_id": run_support.experiment_id(save_dir),
        "execution_start_time": datetime.now().astimezone().isoformat(),
    }
    handlers: list[logging.Handler] = []
    try:
        handlers = run_support.setup_run_logging(save_dir / run_support.RUN_LOG_FILE)
        postprocessing.save_experiment_parameters(save_dir, settings.snapshot)
        metadata = {
            **run_support.collect_run_metadata(save_dir, Path(config_path)),
            "data_sources": dataclasses.asdict(raw.sources),
        }
        log.info("Configuration: %s", settings.config_path)
        log.info("Experiment ID: %s; results: %s", metadata["experiment_id"], save_dir)
        sources = raw.sources
        log.info(
            "Weather variables from %s snapshot %s",
            sources.observations.dataset_name,
            sources.observations.snapshot_id,
        )
        log.info(
            "Precipitation from %s snapshot %s, equal to %s's in every hour both observed; "
            "hours only one of them observed are not compared",
            sources.precipitation.dataset_name,
            sources.precipitation.snapshot_id,
            sources.observations.dataset_name,
        )
        log.info(
            "Timezone %s (standard offset UTC %+g h) from %s snapshot %s",
            sources.timezone_name,
            sources.utc_offset_hours,
            sources.climate_stations.dataset_name,
            sources.climate_stations.snapshot_id,
        )
        log.info(
            "Climate record %s: %s hours in the period, %s analysed, %s outliers above %.1f mm "
            "removed",
            settings.data.climate_id,
            len(raw.hourly),
            len(clean.hourly),
            len(clean.removed_outliers),
            clean.outlier_bound_mm,
        )
        summary = run_study(settings, raw, clean, save_dir)
        postprocessing.save_run_summary(save_dir, summary)
    except BaseException as error:
        log.exception("Workflow did not complete; saving failure metadata")
        try:
            postprocessing.save_run_metadata(save_dir, metadata, error)
        except Exception:
            log.exception("Could not save run metadata; preserving the original workflow error")
        raise
    else:
        metadata = postprocessing.save_run_metadata(save_dir, metadata, None)
        log.info("Experiment completed in %.2f min.", metadata["execution_duration_min"])
        return save_dir
    finally:
        run_support.close_run_logging(handlers)


if __name__ == "__main__":
    main()
