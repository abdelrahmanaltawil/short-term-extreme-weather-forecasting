"""Writing results: stage tables, trained models, experiment parameters, run summary and metadata."""

# Postponed annotations keep the model types for the signatures only; nothing here needs
# TensorFlow or scikit-learn loaded to write a table.
from __future__ import annotations

import logging
import math
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import joblib
import numpy as np
import pandas as pd
import yaml

from helpers.run_support import EXPERIMENT_PARAMETERS_FILE, RUN_METADATA_FILE, RUN_SUMMARY_FILE

if TYPE_CHECKING:
    import keras
    from sklearn.ensemble import RandomForestClassifier

log = logging.getLogger("postprocessing")

# File names of the saved models inside their stage folders.
NETWORK_FILE = "model.keras"
FOREST_FILE = "model.joblib"


def save_data(datasets: dict[str, pd.DataFrame], save_dir: Path) -> None:
    """Write each table to CSV under the run directory; NaN becomes an empty cell.

    A table without rows is written as its header, so the files a stage leaves never
    depend on the data.

    Args:
        datasets: ``{relative path: table}``; parent folders are created.
        save_dir: Run directory the paths are relative to.
    """
    for filename, data in datasets.items():
        numeric = data.select_dtypes("number").to_numpy(dtype=float, na_value=np.nan)
        if np.isinf(numeric).any():
            raise ValueError(f"{filename} contains infinite values.")
        path = save_dir / filename
        path.parent.mkdir(parents=True, exist_ok=True)
        data.to_csv(path, index=False)
        if data.empty:
            log.info("Saved %s to %s with no rows, header only", path.name, path.parent.name)
        else:
            log.info("Saved %s to %s (%d rows)", path.name, path.parent.name, len(data))


def save_network(model: keras.Model, stage_dir: Path) -> None:
    """Save a trained Keras network (architecture, weights, optimizer state) in its stage folder."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    model.save(stage_dir / NETWORK_FILE)
    log.info("Saved %s to %s", NETWORK_FILE, stage_dir.name)


def save_random_forest(model: RandomForestClassifier, stage_dir: Path) -> None:
    """Save a fitted random forest with joblib in its stage folder."""
    stage_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, stage_dir / FOREST_FILE)
    log.info("Saved %s to %s", FOREST_FILE, stage_dir.name)


def save_experiment_parameters(save_dir: Path, parameters: dict) -> None:
    """Save the validated settings the run uses, before any calculation starts.

    Args:
        save_dir: Run directory.
        parameters: `Settings.snapshot`, the complete validated configuration.
    """
    _write_yaml(save_dir / EXPERIMENT_PARAMETERS_FILE, parameters)


def save_run_summary(save_dir: Path, run_summary: dict) -> None:
    """Save the outcome scalars of every stage.

    Args:
        save_dir: Run directory.
        run_summary: Summary assembled by the workflow from the stage records.
    """
    _write_yaml(save_dir / RUN_SUMMARY_FILE, run_summary)


def save_run_metadata(save_dir: Path, metadata: dict, error: BaseException | None) -> dict:
    """Set the final status and timing, then save the run metadata.

    Args:
        save_dir: Run directory.
        metadata: Metadata collected at startup.
        error: The exception that stopped the run, or None on completion.

    Returns:
        The metadata as written, with final status, end time and duration.
    """
    ended = datetime.now().astimezone()
    started = datetime.fromisoformat(metadata["execution_start_time"])
    if error is None:
        status = "completed"
    elif isinstance(error, KeyboardInterrupt):
        status = "interrupted"
    else:
        status = "failed"
    completed = {
        **metadata,
        "status": status,
        "execution_end_time": ended.isoformat(),
        "execution_duration_min": round((ended - started).total_seconds() / 60, 2),
    }
    if error is not None:
        completed["error_type"] = type(error).__name__
        completed["error_message"] = str(error)
    _write_yaml(save_dir / RUN_METADATA_FILE, completed)
    return completed


def _write_yaml(path: Path, data: dict) -> None:
    # Convert before opening: a rejected value must not leave a truncated record behind.
    text = yaml.safe_dump(_plain(data), sort_keys=False)
    # Replace in one step: the metadata's status marks a run as completed, so a run stopped
    # while writing it must not leave a readable half.
    partial = path.with_name(f"{path.name}.partial")
    partial.write_text(text, encoding="utf-8")
    partial.replace(path)
    log.info("Saved %s", path.name)


def _plain(value: object) -> object:
    """Plain YAML values: numpy scalars become Python numbers; NaN and inf are rejected."""
    if isinstance(value, dict):
        return {_plain(key): _plain(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(item) for item in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        raise ValueError(f"Cannot save the non-finite value {value}.")
    return value
