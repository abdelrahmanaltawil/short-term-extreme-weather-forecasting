"""Run directories, run logging, startup provenance, and finding and reading completed runs."""

import getpass
import hashlib
import importlib.metadata
import logging
import os
import platform
import socket
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

import pandas as pd
import research_store
import yaml

from helpers.definitions import config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
# The research store is installed from its own repository (the sibling database checkout) and
# versioned apart from this one. Its code decides the units, intervals and clocks of the record.
STORE_PACKAGE = Path(research_store.__file__).resolve().parent
LOG_FORMAT = "%(asctime)s | %(levelname)-7s | %(name)-24s | %(message)s"
LOG_DATE_FORMAT = "%Y-%m-%d %H:%M:%S"
# Component loggers whose records go to the console and the run log.
RUN_LOGGERS = ("workflow", "postprocessing")
# Distributions whose versions can change the results: seeded networks repeat bit for bit
# only with the same TensorFlow, Keras and NumPy, and the store's reader shapes the record.
RECORDED_PACKAGES = (
    "tensorflow",
    "keras",
    "numpy",
    "pandas",
    "scikit-learn",
    "scipy",
    "statsmodels",
    "research-data-store",
)
# Run folders are named "<study> -- <YYYYmmdd_HHMMSS> -- <id>".
NAME_SEPARATOR = " -- "
# The records every run folder holds beside its stage folders.
RUN_LOG_FILE = "00_run_logs.log"
EXPERIMENT_PARAMETERS_FILE = "00_experiment_parameters.yaml"
RUN_SUMMARY_FILE = "00_run_summary.yaml"
RUN_METADATA_FILE = "00_run_metadata.yaml"

log = logging.getLogger("workflow.run_support")


def create_save_dir(base_dir: Path, study_name: str) -> Path:
    """Create the run directory, named for the study, timestamp and a short random ID.

    Args:
        base_dir: Results root from the configuration.
        study_name: Readable name that starts the folder name.

    Returns:
        The created run directory.
    """
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = uuid.uuid4().hex[:4]
    save_dir = Path(base_dir) / NAME_SEPARATOR.join((study_name, timestamp, run_id))
    save_dir.mkdir(parents=True, exist_ok=False)
    return save_dir


def experiment_id(save_dir: Path) -> str:
    """The short random ID that ends the run folder name."""
    return save_dir.name.split(NAME_SEPARATOR)[-1]


def setup_run_logging(log_file: Path) -> list[logging.Handler]:
    """Send INFO records of the workflow components to the console and the run log.

    Returns:
        The handlers, for `close_run_logging` to release at teardown.
    """
    formatter = logging.Formatter(LOG_FORMAT, LOG_DATE_FORMAT)
    handlers: list[logging.Handler] = [
        logging.StreamHandler(sys.stdout),
        logging.FileHandler(log_file, encoding="utf-8"),
    ]
    for handler in handlers:
        handler.setFormatter(formatter)
    for name in RUN_LOGGERS:
        component = logging.getLogger(name)
        component.setLevel(logging.INFO)
        component.propagate = False
        for handler in handlers:
            component.addHandler(handler)
    return handlers


def close_run_logging(handlers: list[logging.Handler]) -> None:
    """Detach and close the handlers of a finished run; its loggers return to their defaults."""
    for name in RUN_LOGGERS:
        component = logging.getLogger(name)
        for handler in handlers:
            component.removeHandler(handler)
        component.setLevel(logging.NOTSET)
        component.propagate = True
    for handler in handlers:
        handler.close()


def collect_run_metadata(save_dir: Path, config_path: Path) -> dict:
    """Capture environment and code provenance once, before any calculation.

    Args:
        save_dir: Run directory, whose name ends with the experiment ID.
        config_path: The configuration file the run was started with.

    Returns:
        Startup metadata with status "running", including the revisions of this repository
        and of the research store's.
    """
    store_repository = _store_repository()
    return {
        "experiment_id": experiment_id(save_dir),
        "execution_start_time": datetime.now().astimezone().isoformat(),
        "status": "running",
        "config_path": str(config_path),
        "git_commit": get_git_revision_hash(PROJECT_ROOT),
        "git_dirty": _git_dirty(PROJECT_ROOT),
        "research_store_commit": (
            get_git_revision_hash(store_repository) if store_repository else "unknown"
        ),
        "research_store_git_dirty": _git_dirty(store_repository) if store_repository else None,
        "source_sha256": {
            str(path.relative_to(PROJECT_ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for folder in ("src", "scripts")
            for path in sorted((PROJECT_ROOT / folder).rglob("*.py"))
        },
        "package_versions": {name: _package_version(name) for name in RECORDED_PACKAGES},
        "python_version": sys.version,
        "platform": platform.platform(),
        "user": getpass.getuser(),
        "hostname": socket.gethostname(),
        "working_directory": os.getcwd(),
        "command": " ".join(sys.argv),
    }


def get_git_revision_hash(directory: Path) -> str:
    """Current commit of the repository holding ``directory``, or ``unknown`` if unreadable."""
    try:
        revision = _git(directory, "rev-parse", "HEAD")
    except OSError as error:
        log.warning("Could not collect Git provenance of %s: %s", directory, error)
        return "unknown"
    return revision.stdout.strip() if revision.returncode == 0 else "unknown"


def _store_repository() -> Path | None:
    """The repository of the installed research store; None when it has none of its own.

    A store installed into this repository's environment would otherwise report this
    repository's commit as its own.
    """
    store = _git_toplevel(STORE_PACKAGE)
    return store if store is not None and store != _git_toplevel(PROJECT_ROOT) else None


def _package_version(name: str) -> str | None:
    """Installed version of distribution ``name``, or None if it is not installed."""
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _git_dirty(directory: Path) -> bool | None:
    try:
        status = _git(directory, "status", "--porcelain")
    except OSError:
        return None
    return bool(status.stdout.strip()) if status.returncode == 0 else None


def _git_toplevel(directory: Path) -> Path | None:
    try:
        toplevel = _git(directory, "rev-parse", "--show-toplevel")
    except OSError:
        return None
    return Path(toplevel.stdout.strip()).resolve() if toplevel.returncode == 0 else None


def _git(directory: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", *arguments], cwd=directory, capture_output=True, text=True, check=False
    )


def completed_run_settings(run_dir: Path) -> config.Settings:
    """The validated settings of a run that completed; any other run is refused.

    Readers of saved results use this so that a failed or interrupted run never
    stands in for a finished one, and old results are read with their own settings.
    """
    run_dir = Path(run_dir)
    if not (run_dir / RUN_METADATA_FILE).is_file():
        raise FileNotFoundError(f"{run_dir} has no run metadata; it is not a workflow run.")
    status = _run_metadata(run_dir).get("status")
    if status != "completed":
        raise ValueError(f"{run_dir} did not complete (status: {status}).")
    return config.load(run_dir / EXPERIMENT_PARAMETERS_FILE)


def read_table(run_dir: Path, name: str) -> pd.DataFrame:
    """A saved stage table, its floats read back exactly as they were written.

    Args:
        run_dir: The run folder.
        name: The table's path inside it, as the stage's ``tables()`` keys it.
    """
    path = Path(run_dir) / name
    if not path.is_file():
        raise FileNotFoundError(f"{path} is missing; the run did not save that table.")
    return pd.read_csv(path, float_precision="round_trip")


def read_summary(run_dir: Path) -> dict:
    """The outcome scalars of every stage of a run, as the workflow saved them."""
    return yaml.safe_load((Path(run_dir) / RUN_SUMMARY_FILE).read_text(encoding="utf-8"))


def latest_completed_run(results_dir: Path) -> Path:
    """The newest completed run under a results root.

    Runs are ordered by the timestamp in their names, which has whole seconds; runs started
    in the same second are ordered by the start time their metadata records.
    """
    results_dir = Path(results_dir)
    if not results_dir.is_dir():
        raise FileNotFoundError(f"No results folder {results_dir}. Run src/workflow.py first.")
    started = {}
    for run_dir in results_dir.iterdir():
        if not (run_dir.is_dir() and NAME_SEPARATOR in run_dir.name):
            continue
        metadata = _run_metadata(run_dir)
        if metadata.get("status") == "completed":
            started[run_dir] = (
                run_dir.name.split(NAME_SEPARATOR)[1],
                datetime.fromisoformat(metadata["execution_start_time"]),
            )
    if not started:
        raise FileNotFoundError(f"No completed run in {results_dir}. Run src/workflow.py first.")
    return max(started, key=lambda run_dir: started[run_dir])


def _run_metadata(run_dir: Path) -> dict:
    """A run's saved metadata; empty when it is missing or unreadable."""
    metadata_path = run_dir / RUN_METADATA_FILE
    if not metadata_path.is_file():
        return {}
    try:
        metadata = yaml.safe_load(metadata_path.read_text(encoding="utf-8"))
    except yaml.YAMLError:
        return {}  # a run stopped while writing its metadata never completed
    return metadata if isinstance(metadata, dict) else {}
