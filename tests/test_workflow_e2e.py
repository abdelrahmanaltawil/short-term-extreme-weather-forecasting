"""`python src/workflow.py` from a working directory: the command users run.

The subprocess reads the synthetic store: a `sitecustomize` module on its PYTHONPATH, which
Python imports at startup, replaces `research_store.load` with the fake of
`tests/fake_store.py` before the workflow starts. The command, the working directory and the
workflow are unchanged. The configured store path does not exist, so if the fake were not
installed the run would stop with the real loader's error instead of reading another store.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from tests.fake_store import SNAPSHOTS
from tests.test_workflow_api import (
    RUN_LOG_COMPONENTS,
    RUN_RECORDS,
    STAGE_FOLDERS,
    small_settings,
    write_config,
)

ROOT = Path(__file__).resolve().parents[1]
WORKFLOW = ROOT / "src/workflow.py"
# The datasets a run names, in the order of `SNAPSHOTS`.
DATASET_ROLES = ("observations", "precipitation", "climate_stations")
RUN_NAME = re.compile(r"^Extreme rainfall forecasting -- \d{8}_\d{6} -- [0-9a-f]{4}$")
SITE_CUSTOMIZE = '''"""Serve the synthetic research store to the workflow run by this interpreter."""

import importlib.util
import sys

import research_store

spec = importlib.util.spec_from_file_location("fake_store", {fake_store!r})
fake_store = sys.modules["fake_store"] = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fake_store)
research_store.load = fake_store.SyntheticRecord.generate().store().load
'''


def run_workflow(working_directory: Path, site: Path | None = None) -> subprocess.CompletedProcess:
    """Run the workflow from `working_directory`, with the fake store when `site` holds it."""
    environment = dict(os.environ)
    if site is not None:
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(site), *filter(None, [environment.get("PYTHONPATH")])]
        )
    return subprocess.run(
        [sys.executable, "-B", str(WORKFLOW)],
        cwd=working_directory,
        env=environment,
        capture_output=True,
        text=True,
        timeout=300,
        check=False,
    )


def fake_store_site(directory: Path) -> Path:
    """A folder whose `sitecustomize` installs the synthetic store in any Python it starts."""
    (directory / "sitecustomize.py").write_text(
        SITE_CUSTOMIZE.format(fake_store=str(ROOT / "tests/fake_store.py")), encoding="utf-8"
    )
    return directory


def default_config(base: Path, settings: dict) -> Path:
    return write_config(base / "data/inputs/config/config.yaml", settings)


@pytest.fixture(scope="module")
def completed(tmp_path_factory):
    base = tmp_path_factory.mktemp("e2e")
    default_config(base, small_settings("data/results", "no-store-here"))
    return base, run_workflow(base, fake_store_site(tmp_path_factory.mktemp("site")))


def test_default_command_completes(completed):
    _, result = completed

    assert result.returncode == 0, result.stderr


def test_results_land_in_one_named_run_folder_under_the_working_directory(completed):
    base, _ = completed

    (run_dir,) = (base / "data/results").iterdir()

    assert RUN_NAME.match(run_dir.name)
    for record in RUN_RECORDS:
        assert (run_dir / record).is_file()
    assert sorted(p.name for p in run_dir.iterdir() if p.is_dir()) == STAGE_FOLDERS


def test_metadata_records_the_command_and_the_snapshots_it_read(completed):
    base, _ = completed
    (run_dir,) = (base / "data/results").iterdir()

    metadata = yaml.safe_load((run_dir / "00_run_metadata.yaml").read_text(encoding="utf-8"))

    assert metadata["status"] == "completed"
    assert metadata["command"] == str(WORKFLOW)
    assert Path(metadata["working_directory"]).resolve() == base.resolve()
    assert metadata["config_path"] == "data/inputs/config/config.yaml"
    sources = metadata["data_sources"]
    assert [sources[role]["snapshot_id"] for role in DATASET_ROLES] == list(SNAPSHOTS.values())


def test_console_shows_the_labelled_run_log(completed):
    _, result = completed

    assert all(component in result.stdout for component in RUN_LOG_COMPONENTS)
    assert "Experiment completed in" in result.stdout


def test_invalid_configuration_exits_with_an_error_and_no_run(tmp_path):
    settings = small_settings("data/results", "no-store-here")
    settings["analysis"]["forecasting"]["held_out_fraction"] = 1.0
    default_config(tmp_path, settings)

    result = run_workflow(tmp_path)

    assert result.returncode != 0
    assert "analysis.forecasting.held_out_fraction" in result.stderr
    assert not (tmp_path / "data/results").exists()


def test_a_store_that_does_not_exist_exits_with_an_error_and_no_run(tmp_path):
    default_config(tmp_path, small_settings("data/results", "no-store-here"))

    result = run_workflow(tmp_path)

    assert result.returncode != 0
    assert "Store catalogue does not exist" in result.stderr
    assert not (tmp_path / "data/results").exists()
    assert not (tmp_path / "no-store-here").exists()
