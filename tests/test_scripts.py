"""Paper scripts: safe to import, read only completed runs, and check or draw from saved tables.

Most tests read a hand-built run holding the published numbers, which a small synthetic
workflow run cannot reach. One test holds that run to the layout of a run the workflow wrote,
so a renamed table, column or summary key fails here too.
"""

import shutil
import subprocess
import sys
from pathlib import Path
from textwrap import dedent

import numpy as np
import pandas as pd
import pytest
import research_store
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import paper_figures
import verify_paper

import postprocessing
import workflow
from helpers import run_support, stages
from helpers.analysis.evaluation import AVERAGES
from helpers.analysis.sigma_classification import sigma_limits
from helpers.definitions import config
from helpers.definitions.value_domain import (
    CLASS_COLUMN,
    PRECIPITATION_COLUMN,
    TIME_INDEX,
    RainfallClass,
    SigmaLimits,
)
from tests.test_workflow_api import small_settings, write_config

PROJECT_ROOT = Path(__file__).resolve().parents[1]
STUDY_NAME = "Extreme rainfall forecasting"
PAPER_SCRIPTS = (paper_figures, verify_paper)
PUBLISHED_FIGURES = (
    "Rainfall_Frequency_Distribution.pdf",
    "Rainfall_Sigma_Classes.pdf",
    "LSTM_Loss.pdf",
    "LSTM_Precision.pdf",
    "LSTM_Recall.pdf",
    "LSTM_Testing.pdf",
)
PAPER_CLAIMS = 13  # from the paper's notebook
CLAIMS = PAPER_CLAIMS + 9  # and from the multivariate notebook's forest report
# Enough analysed hours of the figure's year for the band labels, which sit at hour 250.
SYNTHETIC_HOURS = 24 * 14
STARTED = "2026-01-01T00:00:00+00:00"  # start time recorded in the synthetic runs' metadata


@pytest.fixture(scope="module")
def completed_run(tmp_path_factory) -> Path:
    """A completed run holding the published numbers, written with the workflow's writers.

    The tables verify_paper reads hold the full run's values; the hourly series and the
    LSTM tables that only the figures read are small synthetic stand-ins.
    """
    run_dir = start_run(tmp_path_factory.mktemp("results"))
    precipitation = synthetic_precipitation()
    limits = sigma_limits(precipitation)
    postprocessing.save_data(
        published_tables() | figure_tables(precipitation, limits) | lstm_tables(), run_dir
    )
    postprocessing.save_run_summary(run_dir, run_summary(limits))
    postprocessing.save_run_metadata(run_dir, {"execution_start_time": STARTED}, None)
    return run_dir


@pytest.fixture(scope="module")
def workflow_run(synthetic, tmp_path_factory) -> Path:
    """A run the workflow wrote from the synthetic record, with every classifier."""
    base = tmp_path_factory.mktemp("workflow")
    settings = small_settings(str(base / "results"), str(base / "store"))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(research_store, "load", synthetic.store().load)
        return workflow.main(write_config(base / "config.yaml", settings))


def start_run(results_dir: Path) -> Path:
    """A run folder with the shipped settings, as the workflow creates it before any stage."""
    run_dir = run_support.create_save_dir(results_dir, STUDY_NAME)
    settings = config.load(PROJECT_ROOT / "data/inputs/config/config.yaml")
    postprocessing.save_experiment_parameters(run_dir, settings.snapshot)
    return run_dir


def without_model(completed_run: Path, run_dir: Path, model: str, folder: str) -> Path:
    """A copy of the completed run whose settings disabled one model, as the workflow saves it."""
    shutil.copytree(completed_run, run_dir)
    shutil.rmtree(run_dir / folder)
    parameters = yaml.safe_load(
        (run_dir / run_support.EXPERIMENT_PARAMETERS_FILE).read_text(encoding="utf-8")
    )
    parameters["analysis"]["forecasting"][model]["enabled"] = False
    postprocessing.save_experiment_parameters(run_dir, parameters)
    summary = run_support.read_summary(run_dir)
    postprocessing.save_run_summary(run_dir, summary | {model: None})
    return run_dir


def header(path: Path) -> list[str]:
    return pd.read_csv(path, nrows=0).columns.tolist()


def key_paths(mapping: dict, prefix: str = "") -> set[str]:
    """Every key of a nested mapping, as a dotted path."""
    paths = set()
    for key, value in mapping.items():
        paths.add(f"{prefix}{key}")
        if isinstance(value, dict):
            paths |= key_paths(value, f"{prefix}{key}.")
    return paths


def published_tables() -> dict[str, pd.DataFrame]:
    """The tables verify_paper reads, with the values of the full run."""
    class_hours = np.array([80485, 6548, 318, 264])  # in intensity order
    return {
        "02_record_statistics/01_stationarity.csv": pd.DataFrame(
            {
                "series": ["cleaned", "cleaned_wet_hours"],
                "statistic": [-37.43170518748804, -8.803923869295378],
                "p_value": [0.0, 2.0763494316117454e-14],
                "used_lags": [56, 35],
                "n_observations": [87558, 7094],
                "critical_1pct": [-3.430424687541096, -3.4312721409364793],
                "critical_5pct": [-2.8615730106713464, -2.861947513058646],
                "critical_10pct": [-2.5667875704342444, -2.5669869151351037],
            }
        ),
        "02_record_statistics/02_descriptive_statistics.csv": pd.DataFrame(
            {
                "series": ["raw", "raw_wet_hours", "cleaned", "cleaned_wet_hours"],
                "count": [87617, 7132, 87615, 7130],
                "mean": [
                    0.09826974217332253,
                    1.2072490185081324,
                    0.09729155966444103,
                    1.1955399719495092,
                ],
                "std": [
                    0.6760515651469191,
                    2.067982690595431,
                    0.6437054395040709,
                    1.9440107378272806,
                ],
                "min": [0.0, 0.1, 0.0, 0.1],
                "q25": [0.0, 0.2, 0.0, 0.2],
                "median": [0.0, 0.6, 0.0, 0.6],
                "q75": [0.0, 1.3, 0.0, 1.3],
                "max": [48.8, 48.8, 29.0, 29.0],
            }
        ),
        "04_sigma_classification/03_class_frequency.csv": pd.DataFrame(
            {
                CLASS_COLUMN: [str(rainfall_class) for rainfall_class in RainfallClass],
                "hours": class_hours,
                "proportion": class_hours / class_hours.sum(),
            }
        ),
        "08_random_forest/04_classification_report.csv": pd.DataFrame(
            {
                CLASS_COLUMN: [
                    *(str(rainfall_class) for rainfall_class in RainfallClass),
                    *AVERAGES,
                ],
                "precision": [
                    0.9639731066852721,
                    0.4238178633975482,
                    0.027777777777777776,
                    0.03773584905660377,
                    0.36332614922930045,
                    0.9178565307239824,
                ],
                "recall": [
                    0.9432720953326713,
                    0.37753510140405616,
                    0.25925925925925924,
                    0.05714285714285714,
                    0.40930232828471097,
                    0.8962210297979222,
                ],
                "f1_score": [
                    0.953510257858084,
                    0.39933993399339934,
                    0.05017921146953405,
                    0.045454545454545456,
                    0.3621209871938907,
                    0.9065419891306177,
                ],
                "support": [8056, 641, 27, 35, 8759, 8759],
            }
        ),
    }


def synthetic_precipitation() -> pd.Series:
    """Two weeks of 2018 in which about a quarter of the hours are wet [mm]."""
    rng = np.random.default_rng(7)
    time = pd.date_range("2018-01-01", periods=SYNTHETIC_HOURS, freq="h", name=TIME_INDEX)
    wet = rng.random(len(time)) < 0.25
    amounts = np.round(0.1 + rng.gamma(0.6, 2.5, len(time)), 1)
    return pd.Series(np.where(wet, amounts, 0.0), index=time, name="precipitation")


def figure_tables(precipitation: pd.Series, limits: SigmaLimits) -> dict[str, pd.DataFrame]:
    """The hourly tables the sigma-class figure reads, classified by the study's rule."""
    classes = limits.classify(precipitation)
    return {
        "01_input_record/01_hourly_precipitation.csv": pd.DataFrame(
            {TIME_INDEX: precipitation.index, PRECIPITATION_COLUMN: precipitation.to_numpy()}
        ),
        "04_sigma_classification/02_hourly_classes.csv": pd.DataFrame(
            {TIME_INDEX: classes.index, CLASS_COLUMN: classes.astype(str).to_numpy()}
        ),
    }


def lstm_tables() -> dict[str, pd.DataFrame]:
    """A three-epoch history and a test split just long enough for the published window."""
    rng = np.random.default_rng(11)
    windows = paper_figures.TEST_WINDOW_START + paper_figures.TEST_WINDOW_HOURS
    names = np.array([str(rainfall_class) for rainfall_class in RainfallClass])
    probabilities = rng.dirichlet(np.ones(len(names)), size=windows)
    return {
        "06_lstm/01_training_history.csv": pd.DataFrame(
            {
                "epoch": [1, 2, 3],
                "loss": [1.29, 1.20, 1.14],
                "precision": [0.94, 0.97, 0.96],
                "recall": [0.18, 0.52, 0.61],
                "val_loss": [0.68, 0.57, 0.60],
                "val_precision": [0.98, 0.98, 0.97],
                "val_recall": [0.82, 0.84, 0.85],
            }
        ),
        "06_lstm/02_test_predictions.csv": pd.DataFrame(
            {
                TIME_INDEX: pd.date_range("2024-03-06 15:00", periods=windows, freq="h"),
                "actual": rng.choice(names, windows),
                "predicted": rng.choice(names, windows),
                **{
                    column: probabilities[:, position]
                    for position, column in enumerate(stages.PROBABILITY_COLUMNS.values())
                },
            }
        ),
    }


def run_summary(limits: SigmaLimits) -> dict:
    """The summary sections the scripts read: the full run's values, synthetic sigma limits."""
    return {
        "input_record": {
            "raw_hours": 98504,
            "missing_precipitation_hours": 10887,
            "observed_hours": 87617,
            "wet_hours": 7132,
            "outlier_bound_mm": 33.2,
            "removed_outliers": 2,
            "cleaned_hours": 87615,
            "cleaned_wet_hours": 7130,
            "first_observed_hour": "2013-12-10T16:00:00",
            "last_observed_hour": "2025-03-06T23:00:00",
        },
        "sigma_classification": {
            "wet_mean_mm": limits.wet_mean,
            "wet_std_mm": limits.wet_std,
            "limits_mm": list(limits.limits),
        },
        "random_forest": {
            "accuracy": 0.8962210297979222,
            "macro_f1": 0.3621209871938907,
            "recall": {
                "No-Rainfall": 0.9432720953326713,
                "1 sigma": 0.37753510140405616,
                "2 sigma": 0.25925925925925924,
                "3 sigma": 0.05714285714285714,
            },
        },
    }


def claim_lines(output: str) -> list[str]:
    return [line for line in output.splitlines() if line.startswith("[")]


def test_importing_the_paper_scripts_runs_nothing(tmp_path):
    check_imports = dedent(
        """\
        import importlib
        import os
        import sys

        root = sys.argv[1]
        sys.path[:0] = [root + "/scripts", root + "/src"]
        # What the scripts import is loaded first, so only their own import is watched.
        import matplotlib.figure
        import pandas
        import yaml
        from helpers import run_support

        def reject_writes(event, arguments):
            if event == "os.mkdir":
                raise AssertionError("Import attempted to create a directory")
            if event == "open" and arguments[2] & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
                raise AssertionError("Import attempted to write a file")

        sys.addaudithook(reject_writes)
        for name in ("paper_figures", "verify_paper"):
            importlib.import_module(name)
        # Neither script trains or classifies, so the training stack is never loaded.
        loaded = {"keras", "tensorflow", "sklearn"} & set(sys.modules)
        assert not loaded, f"Import loaded {sorted(loaded)}"
        """
    )
    result = subprocess.run(
        [sys.executable, "-B", "-c", check_imports, str(PROJECT_ROOT)],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert result.stdout == ""


@pytest.mark.parametrize("script", PAPER_SCRIPTS, ids=lambda script: script.__name__)
def test_paper_scripts_require_an_explicit_run(script, monkeypatch):
    monkeypatch.delenv("PAPER_RUN", raising=False)

    with pytest.raises(SystemExit, match="Set PAPER_RUN"):
        script.main()


@pytest.mark.parametrize("script", PAPER_SCRIPTS, ids=lambda script: script.__name__)
def test_paper_scripts_refuse_a_run_that_did_not_complete(script, tmp_path, monkeypatch):
    failed_run = start_run(tmp_path / "results")
    postprocessing.save_run_metadata(
        failed_run, {"execution_start_time": STARTED}, RuntimeError("stopped")
    )
    monkeypatch.setenv("PAPER_RUN", str(failed_run))
    monkeypatch.setattr(paper_figures, "FIGURES_DIR", tmp_path / "figures")

    with pytest.raises(ValueError, match=r"did not complete \(status: failed\)"):
        script.main()
    assert not (tmp_path / "figures").exists()


def test_verifier_passes_on_a_run_with_the_published_numbers(completed_run, monkeypatch, capsys):
    monkeypatch.setenv("PAPER_RUN", str(completed_run))

    verify_paper.main()

    claims = claim_lines(capsys.readouterr().out)
    assert len(claims) == CLAIMS and all(claim.startswith("[PASS]") for claim in claims)


def test_the_hand_built_run_has_the_layout_of_a_run_the_workflow_wrote(completed_run, workflow_run):
    tables = [path.relative_to(completed_run) for path in completed_run.rglob("*.csv")]

    assert tables
    for table in tables:
        assert header(workflow_run / table) == header(completed_run / table), table
    hand_built = key_paths(run_support.read_summary(completed_run))
    assert not hand_built - key_paths(run_support.read_summary(workflow_run))


def test_verifier_reads_every_claim_from_a_run_the_workflow_wrote(
    workflow_run, monkeypatch, capsys
):
    monkeypatch.setenv("PAPER_RUN", str(workflow_run))

    # The synthetic record is not the published one, so claims fail; each is still read.
    with pytest.raises(SystemExit) as stopped:
        verify_paper.main()

    assert stopped.value.code == 1
    assert len(claim_lines(capsys.readouterr().out)) == CLAIMS


def test_verifier_checks_the_paper_claims_of_a_run_without_the_forest(
    completed_run, tmp_path, monkeypatch, capsys
):
    run_dir = without_model(
        completed_run, tmp_path / completed_run.name, "random_forest", "08_random_forest"
    )
    monkeypatch.setenv("PAPER_RUN", str(run_dir))

    verify_paper.main()

    output = capsys.readouterr().out
    claims = claim_lines(output)
    assert len(claims) == PAPER_CLAIMS and all(claim.startswith("[PASS]") for claim in claims)
    assert "skipped: the run did not fit the random forest" in output


def test_verifier_exits_1_when_one_number_differs(completed_run, tmp_path, monkeypatch, capsys):
    changed_run = tmp_path / completed_run.name
    shutil.copytree(completed_run, changed_run)
    path = "04_sigma_classification/03_class_frequency.csv"
    frequency = published_tables()[path]
    frequency.loc[frequency[CLASS_COLUMN] == RainfallClass.TWO_SIGMA, "proportion"] = 0.00364
    postprocessing.save_data({path: frequency}, changed_run)
    monkeypatch.setenv("PAPER_RUN", str(changed_run))

    with pytest.raises(SystemExit) as stopped:
        verify_paper.main()

    failures = [line for line in claim_lines(capsys.readouterr().out) if line.startswith("[FAIL]")]
    assert stopped.value.code == 1
    assert failures == ["[FAIL] proportion of 2 sigma hours: 0.003640 (expected 0.003630)"]


@pytest.mark.skipif(shutil.which("latex") is None, reason="the figures set text.usetex")
def test_paper_figures_writes_the_six_published_figures(completed_run, tmp_path, monkeypatch):
    monkeypatch.setenv("PAPER_RUN", str(completed_run))
    monkeypatch.setattr(paper_figures, "FIGURES_DIR", tmp_path / "figures")

    paper_figures.main()

    written = {path.name: path.read_bytes() for path in (tmp_path / "figures").iterdir()}
    assert sorted(written) == sorted(PUBLISHED_FIGURES)
    assert all(document.startswith(b"%PDF-") for document in written.values())


def test_paper_figures_leaves_the_figures_untouched_when_a_table_is_missing(
    completed_run, tmp_path, monkeypatch
):
    incomplete = tmp_path / completed_run.name
    shutil.copytree(completed_run, incomplete)
    (incomplete / "06_lstm/02_test_predictions.csv").unlink()
    figures = tmp_path / "figures"
    figures.mkdir()
    for name in PUBLISHED_FIGURES:
        (figures / name).write_bytes(b"published")
    monkeypatch.setenv("PAPER_RUN", str(incomplete))
    monkeypatch.setattr(paper_figures, "FIGURES_DIR", figures)

    with pytest.raises(FileNotFoundError, match="02_test_predictions.csv is missing"):
        paper_figures.main()
    assert all((figures / name).read_bytes() == b"published" for name in PUBLISHED_FIGURES)


def test_paper_figures_refuses_a_run_without_the_lstm(completed_run, tmp_path, monkeypatch):
    run_dir = without_model(completed_run, tmp_path / completed_run.name, "lstm", "06_lstm")
    monkeypatch.setenv("PAPER_RUN", str(run_dir))
    monkeypatch.setattr(paper_figures, "FIGURES_DIR", tmp_path / "figures")

    with pytest.raises(ValueError, match="did not train the LSTM"):
        paper_figures.main()
    assert not (tmp_path / "figures").exists()
