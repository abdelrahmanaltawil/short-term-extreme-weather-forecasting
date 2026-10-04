"""Run folders, run logging, startup provenance and finding completed runs."""

import hashlib
import importlib.metadata
import logging
import re
import subprocess
import sys
import uuid
from datetime import datetime
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import postprocessing
from helpers import run_support
from helpers.definitions import config

ROOT = Path(__file__).resolve().parents[1]
SHIPPED_CONFIG = ROOT / "data/inputs/config/config.yaml"
STUDY_NAME = "Extreme rainfall forecasting"
RUN_NAME = re.compile(r"^Extreme rainfall forecasting -- \d{8}_\d{6} -- [0-9a-f]{4}$")
FIXED_START = datetime(2026, 1, 2, 3, 4, 5)
GIT_COMMIT = "0123456789abcdef0123456789abcdef01234567"
STORE_COMMIT = "fedcba9876543210fedcba9876543210fedcba98"
REAL_RUN = subprocess.run
PROJECT_SOURCES = {
    "src/workflow.py": "STUDY = 'rainfall'\n",
    "src/helpers/analysis/sequence_dataset.py": "SEQUENCE_LENGTH = 32\n",
    "scripts/verify_paper.py": "CLAIMS = 22\n",
}


def uuid_with_prefix(prefix: str) -> uuid.UUID:
    return uuid.UUID(prefix.ljust(32, "0"))


class FrozenClock(datetime):
    """A `datetime` whose `now` never advances, so every run starts in the same second."""

    @classmethod
    def now(cls, tz=None):
        return FIXED_START


@pytest.fixture
def same_second(monkeypatch):
    monkeypatch.setattr(run_support, "datetime", FrozenClock)


# --- run folders --------------------------------------------------------------------------------


def test_run_folder_is_named_for_the_study_timestamp_and_a_short_id(tmp_path):
    save_dir = run_support.create_save_dir(tmp_path, STUDY_NAME)

    assert RUN_NAME.match(save_dir.name)


def test_run_folder_is_created_under_a_new_results_root(tmp_path):
    save_dir = run_support.create_save_dir(tmp_path / "results", STUDY_NAME)

    assert save_dir.is_dir()
    assert save_dir.parent == tmp_path / "results"


def test_runs_started_in_the_same_second_get_separate_folders(tmp_path, monkeypatch, same_second):
    ids = iter([uuid_with_prefix("1a2b"), uuid_with_prefix("3c4d")])
    monkeypatch.setattr(run_support.uuid, "uuid4", lambda: next(ids))

    first = run_support.create_save_dir(tmp_path, STUDY_NAME)
    second = run_support.create_save_dir(tmp_path, STUDY_NAME)

    assert first != second
    assert first.is_dir() and second.is_dir()


def test_an_existing_run_folder_is_never_reused(tmp_path, monkeypatch, same_second):
    monkeypatch.setattr(run_support.uuid, "uuid4", lambda: uuid_with_prefix("1a2b"))
    run_support.create_save_dir(tmp_path, STUDY_NAME)

    with pytest.raises(FileExistsError):
        run_support.create_save_dir(tmp_path, STUDY_NAME)


def test_experiment_id_is_the_short_id_ending_the_folder_name():
    save_dir = Path("results") / f"{STUDY_NAME} -- 20260102_030405 -- 1a2b"

    assert run_support.experiment_id(save_dir) == "1a2b"


# --- run logging --------------------------------------------------------------------------------


@pytest.fixture
def restore_run_loggers():
    """Run logging reconfigures process-wide loggers; put them back for the other tests."""
    loggers = [logging.getLogger(name) for name in run_support.RUN_LOGGERS]
    saved = [(logger.level, logger.propagate, list(logger.handlers)) for logger in loggers]
    yield
    for logger, (level, propagate, handlers) in zip(loggers, saved, strict=True):
        logger.setLevel(level)
        logger.propagate = propagate
        logger.handlers = handlers


def test_run_log_records_component_messages_with_their_logger_names(tmp_path, restore_run_loggers):
    log_file = tmp_path / "00_run_logs.log"
    handlers = run_support.setup_run_logging(log_file)
    try:
        logging.getLogger("workflow").info("run started")
        logging.getLogger("workflow.stages").info("hours classified")
        logging.getLogger("workflow.training").info("epoch 1/1")
        logging.getLogger("postprocessing").info("tables saved")
    finally:
        run_support.close_run_logging(handlers)

    records = {
        tuple(field.strip() for field in line.split(" | ")[1:])
        for line in log_file.read_text(encoding="utf-8").splitlines()
    }
    assert records >= {
        ("INFO", "workflow", "run started"),
        ("INFO", "workflow.stages", "hours classified"),
        ("INFO", "workflow.training", "epoch 1/1"),
        ("INFO", "postprocessing", "tables saved"),
    }


def test_run_log_leaves_out_debug_records(tmp_path, restore_run_loggers):
    log_file = tmp_path / "00_run_logs.log"
    handlers = run_support.setup_run_logging(log_file)
    try:
        logging.getLogger("workflow.stages").debug("detail")
    finally:
        run_support.close_run_logging(handlers)

    assert "detail" not in log_file.read_text(encoding="utf-8")


def test_closing_run_logging_detaches_its_handlers(tmp_path, restore_run_loggers):
    handlers = run_support.setup_run_logging(tmp_path / "00_run_logs.log")

    run_support.close_run_logging(handlers)

    assert all(logging.getLogger(name).handlers == [] for name in run_support.RUN_LOGGERS)


def test_closing_run_logging_closes_the_log_file(tmp_path, restore_run_loggers):
    handlers = run_support.setup_run_logging(tmp_path / "00_run_logs.log")
    log_stream = next(h for h in handlers if isinstance(h, logging.FileHandler)).stream

    run_support.close_run_logging(handlers)

    assert log_stream.closed


def test_closing_run_logging_returns_the_component_loggers_to_their_defaults(
    tmp_path, restore_run_loggers
):
    handlers = run_support.setup_run_logging(tmp_path / "00_run_logs.log")

    run_support.close_run_logging(handlers)

    loggers = [logging.getLogger(name) for name in run_support.RUN_LOGGERS]
    assert all(logger.propagate and logger.level == logging.NOTSET for logger in loggers)


# --- startup provenance -------------------------------------------------------------------------


def git_of(repositories: dict[Path, str]):
    """A git in which each folder given is a repository at its commit, with a clean tree.

    Other commands (`platform` asks `uname`) run for real.
    """

    def run(args, cwd=None, **kwargs):
        if args[0] != "git":
            return REAL_RUN(args, cwd=cwd, **kwargs)
        directory = Path(cwd)
        root = next((r for r in repositories if r == directory or r in directory.parents), None)
        if root is None:
            return subprocess.CompletedProcess(args, 128, stdout="", stderr="not a git repository")
        answers = {
            ("rev-parse", "HEAD"): f"{repositories[root]}\n",
            ("rev-parse", "--show-toplevel"): f"{root}\n",
            ("status", "--porcelain"): "",
        }
        return subprocess.CompletedProcess(args, 0, stdout=answers[tuple(args[1:])], stderr="")

    return run


@pytest.fixture
def project(tmp_path, monkeypatch) -> Path:
    """A project tree with sources under src/ and scripts/, and files that are not sources.

    The project and the research store's database checkout are two repositories.
    """
    root = tmp_path.resolve() / "project"
    database = tmp_path.resolve() / "database"
    for relative_path, text in PROJECT_SOURCES.items():
        path = root / relative_path
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    (root / "src/notes.txt").write_text("not a source file\n", encoding="utf-8")
    (root / "tests").mkdir()
    (root / "tests/test_model.py").write_text("TESTS = 1\n", encoding="utf-8")
    monkeypatch.setattr(run_support, "PROJECT_ROOT", root)
    monkeypatch.setattr(run_support, "STORE_PACKAGE", database / "src/research_store")
    monkeypatch.setattr(
        run_support.subprocess, "run", git_of({root: GIT_COMMIT, database: STORE_COMMIT})
    )
    return root


@pytest.fixture
def startup_metadata(tmp_path, project) -> dict:
    save_dir = tmp_path / "runs" / f"{STUDY_NAME} -- 20260102_030405 -- 1a2b"
    return run_support.collect_run_metadata(save_dir, Path("data/inputs/config/config.yaml"))


def test_startup_metadata_marks_the_run_as_running(startup_metadata):
    assert startup_metadata["status"] == "running"


def test_startup_metadata_names_the_experiment_and_its_configuration(startup_metadata):
    assert startup_metadata["experiment_id"] == "1a2b"
    assert startup_metadata["config_path"] == "data/inputs/config/config.yaml"


def test_startup_metadata_records_the_git_state(startup_metadata):
    assert (startup_metadata["git_commit"], startup_metadata["git_dirty"]) == (GIT_COMMIT, False)


def test_startup_metadata_records_the_research_store_revision(startup_metadata):
    revision = (
        startup_metadata["research_store_commit"],
        startup_metadata["research_store_git_dirty"],
    )

    assert revision == (STORE_COMMIT, False)


@pytest.mark.parametrize(
    "installed_at",
    ["project/.venv/lib/python3.12/site-packages/research_store", "site-packages/research_store"],
    ids=["inside this repository", "outside any repository"],
)
def test_a_research_store_without_its_own_repository_has_no_revision(
    project, monkeypatch, tmp_path, installed_at
):
    monkeypatch.setattr(run_support, "STORE_PACKAGE", tmp_path.resolve() / installed_at)

    metadata = run_support.collect_run_metadata(tmp_path / "run -- 1 -- 1a2b", Path("config.yaml"))

    assert (metadata["research_store_commit"], metadata["research_store_git_dirty"]) == (
        "unknown",
        None,
    )
    assert metadata["git_commit"] == GIT_COMMIT


def test_source_hashes_cover_the_python_files_under_src_and_scripts(startup_metadata):
    assert set(startup_metadata["source_sha256"]) == set(PROJECT_SOURCES)


def test_source_hashes_are_taken_when_the_run_starts(project, startup_metadata):
    started_with = PROJECT_SOURCES["src/workflow.py"].encode("utf-8")

    (project / "src/workflow.py").write_text("STUDY = 'edited during the run'\n", encoding="utf-8")

    assert startup_metadata["source_sha256"]["src/workflow.py"] == (
        hashlib.sha256(started_with).hexdigest()
    )


def test_startup_metadata_records_the_versions_that_decide_the_results(startup_metadata):
    versions = startup_metadata["package_versions"]

    assert set(versions) == set(run_support.RECORDED_PACKAGES)
    assert versions["tensorflow"] == importlib.metadata.version("tensorflow")
    assert versions["keras"] == importlib.metadata.version("keras")


def test_an_uninstalled_package_is_recorded_without_a_version(project, monkeypatch, tmp_path):
    monkeypatch.setattr(run_support, "RECORDED_PACKAGES", ("no-such-distribution",))

    metadata = run_support.collect_run_metadata(tmp_path / "run -- 1 -- 1a2b", Path("config.yaml"))

    assert metadata["package_versions"] == {"no-such-distribution": None}


def missing_git(args, **kwargs):
    raise FileNotFoundError("git is not installed")


def test_git_commit_is_unknown_when_git_cannot_run(monkeypatch):
    monkeypatch.setattr(run_support.subprocess, "run", missing_git)

    assert run_support.get_git_revision_hash(ROOT) == "unknown"


def test_git_state_is_unknown_when_git_cannot_run(project, monkeypatch, tmp_path):
    monkeypatch.setattr(run_support.subprocess, "run", missing_git)

    metadata = run_support.collect_run_metadata(tmp_path / "run -- 1 -- 1a2b", Path("config.yaml"))

    assert (metadata["git_commit"], metadata["git_dirty"]) == ("unknown", None)
    assert (metadata["research_store_commit"], metadata["research_store_git_dirty"]) == (
        "unknown",
        None,
    )


def test_git_that_cannot_run_is_logged_as_a_warning(monkeypatch, caplog):
    monkeypatch.setattr(run_support.subprocess, "run", missing_git)

    with caplog.at_level(logging.WARNING, logger="workflow.run_support"):
        run_support.get_git_revision_hash(ROOT)

    warnings = [
        record.getMessage()
        for record in caplog.records
        if record.name == "workflow.run_support" and record.levelno == logging.WARNING
    ]
    assert len(warnings) == 1
    assert "git is not installed" in warnings[0]


# --- completed runs -----------------------------------------------------------------------------


def saved_run(
    results_dir: Path, timestamp: str, error: BaseException | None, run_id: str = "1a2b"
) -> Path:
    """A run folder written by the production writers, ended by `error` (None: completed)."""
    run_dir = results_dir / f"{STUDY_NAME} -- {timestamp} -- {run_id}"
    run_dir.mkdir(parents=True)
    postprocessing.save_experiment_parameters(run_dir, config.load(SHIPPED_CONFIG).snapshot)
    startup = {
        "experiment_id": run_support.experiment_id(run_dir),
        "execution_start_time": datetime.now().astimezone().isoformat(),
    }
    postprocessing.save_run_metadata(run_dir, startup, error)
    return run_dir


def test_settings_are_refused_for_a_folder_without_run_metadata(tmp_path):
    with pytest.raises(FileNotFoundError, match="no run metadata"):
        run_support.completed_run_settings(tmp_path)


@pytest.mark.parametrize(
    ("error", "status"),
    [(RuntimeError("training failed"), "failed"), (KeyboardInterrupt(), "interrupted")],
)
def test_settings_are_refused_for_a_run_that_did_not_complete(tmp_path, error, status):
    run_dir = saved_run(tmp_path, "20260102_030405", error)

    with pytest.raises(ValueError, match=rf"did not complete \(status: {status}\)"):
        run_support.completed_run_settings(run_dir)


def test_settings_of_a_completed_run_are_its_validated_settings(tmp_path):
    run_dir = saved_run(tmp_path, "20260102_030405", None)

    settings = run_support.completed_run_settings(run_dir)

    assert settings.snapshot == config.load(SHIPPED_CONFIG).snapshot
    assert settings.config_path == run_dir / "00_experiment_parameters.yaml"


def test_latest_completed_run_is_the_newest_by_the_timestamp_in_its_name(tmp_path):
    saved_run(tmp_path, "20260103_000000", None)
    newest = saved_run(tmp_path, "20260105_000000", None)
    saved_run(tmp_path, "20260104_000000", None)

    assert run_support.latest_completed_run(tmp_path) == newest


@pytest.mark.parametrize("ids", [("0000", "ffff"), ("ffff", "0000")], ids=["a-z", "z-a"])
def test_of_runs_named_in_the_same_second_the_one_started_last_is_the_newest(tmp_path, ids):
    first, second = ids
    saved_run(tmp_path, "20260103_000000", None, run_id=first)
    started_last = saved_run(tmp_path, "20260103_000000", None, run_id=second)

    assert run_support.latest_completed_run(tmp_path) == started_last


@pytest.mark.parametrize("error", [RuntimeError("training failed"), KeyboardInterrupt()])
def test_latest_completed_run_skips_newer_runs_that_did_not_complete(tmp_path, error):
    completed = saved_run(tmp_path, "20260103_000000", None)
    saved_run(tmp_path, "20260105_000000", error)

    assert run_support.latest_completed_run(tmp_path) == completed


def test_latest_completed_run_skips_a_run_that_is_still_running(tmp_path):
    completed = saved_run(tmp_path, "20260103_000000", None)
    running = tmp_path / f"{STUDY_NAME} -- 20260105_000000 -- 3c4d"
    running.mkdir()
    (running / "00_run_metadata.yaml").write_text("status: running\n", encoding="utf-8")

    assert run_support.latest_completed_run(tmp_path) == completed


def test_latest_completed_run_ignores_folders_not_named_as_runs(tmp_path):
    completed = saved_run(tmp_path, "20260103_000000", None)
    reference = tmp_path / "reference"
    reference.mkdir()
    (reference / "00_run_metadata.yaml").write_text("status: completed\n", encoding="utf-8")

    assert run_support.latest_completed_run(tmp_path) == completed


def test_latest_completed_run_is_an_error_when_no_run_completed(tmp_path):
    saved_run(tmp_path, "20260103_000000", RuntimeError("training failed"))
    (tmp_path / "reference").mkdir()

    with pytest.raises(FileNotFoundError, match="No completed run"):
        run_support.latest_completed_run(tmp_path)


def test_a_run_with_truncated_metadata_is_not_taken_as_completed(tmp_path):
    completed = saved_run(tmp_path, "20260101_000000", None)
    truncated = saved_run(tmp_path, "20260102_000000", None)
    (truncated / "00_run_metadata.yaml").write_text("status: [completed\n", encoding="utf-8")

    assert run_support.latest_completed_run(tmp_path) == completed
    with pytest.raises(ValueError, match="status: None"):
        run_support.completed_run_settings(truncated)


def test_a_missing_results_folder_is_reported_as_such(tmp_path):
    with pytest.raises(FileNotFoundError, match="No results folder"):
        run_support.latest_completed_run(tmp_path / "results")
