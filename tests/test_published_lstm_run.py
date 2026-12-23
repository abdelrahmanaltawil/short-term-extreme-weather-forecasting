"""The archived record of the published LSTM run draws the published LSTM figures.

`paper/published_lstm_run/` was recovered from the experiment tracking in the git history. The
figures drawn from it must equal the published PDFs, line for line, or it is not the record of
the published run.
"""

import re
import shutil
import sys
import zlib
from pathlib import Path

import matplotlib
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))

import paper_figures

ROOT = Path(__file__).resolve().parents[1]
ARCHIVE = ROOT / "paper/published_lstm_run"
FIGURES = ROOT / "paper/figures"

needs_latex = pytest.mark.skipif(shutil.which("latex") is None, reason="the figures set usetex")


@pytest.fixture
def publication_style():
    with matplotlib.rc_context():
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        matplotlib.rcParams.update(paper_figures.PUBLICATION_STYLE)
        yield


def archived(name: str) -> pd.DataFrame:
    return pd.read_csv(ARCHIVE / name, float_precision="round_trip")


def drawing(document: bytes) -> bytes:
    """The drawing commands of a one-page PDF, without its fonts and document information."""
    contents = re.search(rb"/Contents (\d+) 0 R", document).group(1)
    page = re.search(
        rb"\n" + contents + rb" 0 obj.*?stream\r?\n(.*?)\r?\nendstream", document, re.DOTALL
    )
    return zlib.decompress(page.group(1))


@needs_latex
@pytest.mark.parametrize("name", ["Loss", "Precision", "Recall"])
def test_the_archived_history_draws_the_published_training_figures(name, publication_style):
    figure = paper_figures.training_figure(archived("training_history.csv"), name.lower(), name)

    published = (FIGURES / f"LSTM_{name}.pdf").read_bytes()
    assert drawing(paper_figures.pdf(figure)) == drawing(published)


@needs_latex
def test_the_archived_window_draws_the_published_testing_figure(publication_style):
    window = archived("testing_window.csv")
    # The figure cuts its window out of the whole test split; only the window is archived.
    start = paper_figures.TEST_WINDOW_START
    predictions = window.set_index(window["hour"] + start).reindex(range(start + len(window)))

    published = (FIGURES / "LSTM_Testing.pdf").read_bytes()
    assert drawing(paper_figures.pdf(paper_figures.testing_figure(predictions))) == drawing(
        published
    )


def test_the_archived_confusion_matrix_counts_the_published_test_windows():
    support = archived("confusion_matrix.csv").set_index("actual").sum(axis=1)

    # The test targets per class of the published split, as the forest's report printed them.
    assert support.to_dict() == {
        "No-Rainfall": 8056,
        "1 sigma": 641,
        "2 sigma": 27,
        "3 sigma": 35,
    }
