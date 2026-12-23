"""Rebuild the six published figures of the IEEE RTSI 2025 paper from a completed workflow run.

The figures in paper/figures/*.pdf were drawn by the "Publication Plot (PDF)" cells of the
original notebook (3sigma-str.ipynb, removed from the tree; git history keeps it at commit
5fe87ef). This script draws them again with the same styling from
a saved run and never re-trains or re-classifies: every value comes from the run's stage
tables and summary. PAPER_RUN selects the run folder (absolute, or relative to the working
directory); it must have completed. The figures set text.usetex, so LaTeX must be installed.

The class-frequency and sigma-class figures depend only on the data: drawn from a run of the
published configuration they equal the published PDFs up to the PDF metadata. The published
LSTM figures come from an unseeded 200-epoch run, so the loss, precision, recall and testing
figures of a new run have the same styling but different curves. The record of the published
run is in paper/published_lstm_run/.

Usage:
    PAPER_RUN="data/results/<run folder>" python scripts/paper_figures.py
"""

import io
import os
import sys
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
import pandas as pd
from matplotlib.figure import Figure

from helpers import run_support
from helpers.definitions.value_domain import (
    CLASS_COLUMN,
    PRECIPITATION_COLUMN,
    TIME_INDEX,
    RainfallClass,
)

FIGURES_DIR = Path(__file__).resolve().parents[1] / "paper" / "figures"

# rcParams of the notebook's publication cell, applied on top of matplotlib's defaults. Its
# figure.figsize is left out: every figure sets its own size.
PUBLICATION_STYLE = {
    "text.usetex": True,
    "font.family": "serif",
    "font.serif": ["Computer Modern Roman"],
    "axes.labelsize": 16,
    "axes.titlesize": 18,
    "font.size": 14,
    "legend.fontsize": 14,
    "xtick.labelsize": 14,
    "ytick.labelsize": 14,
    "figure.dpi": 200,
}
FIGURE_SIZE = (7, 6)  # inches, every figure but the testing one
# The testing figure comes from the notebook's prediction plot, which set its own size.
TESTING_FIGURE_SIZE = (12, 6)

# Class frequency: bars in descending-proportion order take these shades in turn.
BAR_COLOURS = ("black", "dimgray", "darkgray", "gray")
BAR_WIDTH = 0.5
# The two rare classes' bars are too short to read, so their proportions are printed above
# them, this far above the bar top (in proportion units).
LABELLED_CLASSES = (RainfallClass.TWO_SIGMA, RainfallClass.THREE_SIGMA)
BAR_LABEL_GAP = 0.01

# Sigma classes: the wet hours of one year, drawn against the mean of all wet hours and the
# first two limits.
SIGMA_FIGURE_YEAR = 2018
WET_HOUR_COLOUR = "lightgray"
# One scatter per wet class in this order, as the notebook drew them: drawn at once the points
# would look the same, but this way the PDF is identical to the published one.
WET_CLASSES = (RainfallClass.ONE_SIGMA, RainfallClass.TWO_SIGMA, RainfallClass.THREE_SIGMA)
MEAN_COLOUR = "red"
# Index among the year's analysed hours (the 251st hour) where the band labels sit, clear of
# the arrows drawn at the year's first hour.
BAND_LABEL_HOUR = 250
# Only every third automatic date tick is kept, so the date labels do not overlap.
DATE_TICK_STRIDE = 3

# Training curves.
TRAINING_COLOUR = "black"
VALIDATION_COLOUR = "yellowgreen"

# Testing: the published window of consecutive test windows. It is a position in the test
# split; with the published sequence length and split it starts at 2024-11-19 11:00 LST.
TEST_WINDOW_START = 6178
TEST_WINDOW_HOURS = 24
PREDICTED_COLOUR = "red"
ACTUAL_COLOUR = "black"


@dataclass(frozen=True)
class Band:
    """A band of the sigma-class figure, drawn above its lower edge."""

    label: str
    colour: str  # of the label, its box and the limit line that closes the band
    label_height_mm: float  # of the label above the band's lower edge


# From the wet-hour mean up: mean to first limit, first to second limit, and above the second.
BANDS = (
    Band(r"$\sigma$ (Low)", "green", 0.65),
    Band(r"$2\sigma$ (Moderate)", "darkgoldenrod", 0.65),
    Band(r"$3 \sigma$ (Extreme)", "red", 3.5),
)


def main() -> None:
    """Draw the six published figures from the run PAPER_RUN names and write them together."""
    if "PAPER_RUN" not in os.environ:
        raise SystemExit("Set PAPER_RUN to a completed workflow run folder (paper/REPRODUCE.md).")
    run_dir = Path(os.environ["PAPER_RUN"])
    settings = run_support.completed_run_settings(run_dir)
    if not settings.analysis.forecasting.lstm.enabled:
        raise ValueError(f"{run_dir} did not train the LSTM, which four of the figures show.")
    sigma = run_support.read_summary(run_dir)["sigma_classification"]
    frequency = run_support.read_table(run_dir, "04_sigma_classification/03_class_frequency.csv")
    hours = classified_hours(run_dir)
    history = run_support.read_table(run_dir, "06_lstm/01_training_history.csv")
    predictions = run_support.read_table(run_dir, "06_lstm/02_test_predictions.csv")

    # Every figure is rendered before any file is written, so a missing table or a LaTeX
    # error leaves the published figures untouched rather than half replaced.
    with matplotlib.rc_context():
        # The notebook reset matplotlib's defaults first, so no local style leaks in.
        matplotlib.rcParams.update(matplotlib.rcParamsDefault)
        matplotlib.rcParams.update(PUBLICATION_STYLE)
        documents = {
            "Rainfall_Frequency_Distribution.pdf": pdf(class_frequency_figure(frequency)),
            "Rainfall_Sigma_Classes.pdf": pdf(
                sigma_classes_figure(hours, sigma["wet_mean_mm"], sigma["limits_mm"])
            ),
            "LSTM_Loss.pdf": pdf(training_figure(history, "loss", "Loss")),
            "LSTM_Precision.pdf": pdf(training_figure(history, "precision", "Precision")),
            "LSTM_Recall.pdf": pdf(training_figure(history, "recall", "Recall")),
            "LSTM_Testing.pdf": pdf(testing_figure(predictions)),
        }

    FIGURES_DIR.mkdir(parents=True, exist_ok=True)
    for name, document in documents.items():
        (FIGURES_DIR / name).write_bytes(document)
        print(name)
    print(f"done: {len(documents)} figures in {FIGURES_DIR}")


def classified_hours(run_dir: Path) -> pd.DataFrame:
    """Precipitation and rainfall class of every analysed hour, indexed by time."""
    precipitation = run_support.read_table(run_dir, "01_input_record/01_hourly_precipitation.csv")
    classes = run_support.read_table(run_dir, "04_sigma_classification/02_hourly_classes.csv")
    hours = precipitation.merge(classes, on=TIME_INDEX, validate="one_to_one")
    if not len(hours) == len(precipitation) == len(classes):
        raise ValueError(f"{run_dir}: the hourly precipitation and classes cover different hours.")
    hours[TIME_INDEX] = pd.to_datetime(hours[TIME_INDEX])
    return hours.set_index(TIME_INDEX)


def pdf(figure: Figure) -> bytes:
    """The figure as a PDF document, rendered with the rcParams in effect."""
    document = io.BytesIO()
    # Without a creation date, drawing the same run again writes the same bytes.
    figure.savefig(document, format="pdf", metadata={"CreationDate": None})
    return document.getvalue()


def class_frequency_figure(frequency: pd.DataFrame) -> Figure:
    """Proportion of hours in each rainfall class, most frequent first."""
    ordered = frequency.sort_values("proportion", ascending=False, kind="stable")
    figure = Figure(figsize=FIGURE_SIZE)
    axes = figure.subplots()
    bars = axes.bar(
        ordered[CLASS_COLUMN].to_list(),
        ordered["proportion"].to_numpy(),
        color=BAR_COLOURS,
        width=BAR_WIDTH,
    )
    axes.set_xlabel("Rain Intensity")
    axes.set_ylabel("Proportion")
    for rainfall_class, bar in zip(ordered[CLASS_COLUMN], bars, strict=True):
        if rainfall_class in LABELLED_CLASSES:
            height = bar.get_height()
            axes.text(
                bar.get_x() + bar.get_width() / 2,
                height + BAR_LABEL_GAP,
                f"{height:.3}",
                ha="center",
                va="bottom",
                color="black",
            )
    return figure


def sigma_classes_figure(hours: pd.DataFrame, wet_mean: float, limits: list[float]) -> Figure:
    """One year's wet hours with the wet-hour mean, the first two limits and the bands they bound.

    Args:
        hours: Precipitation [mm] and rainfall class of every analysed hour, indexed by time.
        wet_mean: Mean of all analysed wet hours [mm].
        limits: The sigma limits [mm], lowest first.
    """
    year = hours[hours.index.year == SIGMA_FIGURE_YEAR]
    if len(year) <= BAND_LABEL_HOUR:
        raise ValueError(
            f"The sigma-class figure needs more than {BAND_LABEL_HOUR} analysed hours in "
            f"{SIGMA_FIGURE_YEAR}; the run has {len(year)}."
        )
    first_limit, second_limit = limits[:2]
    band_edges = (wet_mean, first_limit, second_limit, year[PRECIPITATION_COLUMN].max())
    arrow_time = year.index.min()
    label_time = year.index[BAND_LABEL_HOUR]

    figure = Figure(figsize=FIGURE_SIZE)
    axes = figure.subplots()
    for rainfall_class in WET_CLASSES:
        wet = year[year[CLASS_COLUMN] == rainfall_class]
        axes.scatter(wet.index, wet[PRECIPITATION_COLUMN], color=WET_HOUR_COLOUR, marker=".")
    axes.axhline(wet_mean, color=MEAN_COLOUR, linestyle="--", label=f"Mean={wet_mean:.2f} mm/h")
    for band, closing_limit in zip(BANDS[:2], (first_limit, second_limit), strict=True):
        axes.axhline(y=closing_limit, color=band.colour, linestyle="-", linewidth=1)
    for band, lower_edge in zip(BANDS, band_edges[:-1], strict=True):
        axes.annotate(
            band.label,
            xy=(label_time, lower_edge),
            xytext=(label_time, lower_edge + band.label_height_mm),
            textcoords="data",
            color=band.colour,
            ha="left",
            va="bottom",
            fontsize=14,
            # usetex ignores weight and family; they are kept as the notebook set them.
            weight="heavy",
            family="sans-serif",
            bbox={"boxstyle": "round,pad=0.3", "edgecolor": band.colour, "facecolor": "white"},
        )
    for lower_edge, upper_edge in pairwise(band_edges):
        axes.annotate(
            "",
            xy=(arrow_time, lower_edge),
            xytext=(arrow_time, upper_edge),
            arrowprops={"arrowstyle": "<|-|>", "color": "black"},
        )
    axes.set_xlabel("Time (hr)")
    axes.set_xticks(axes.get_xticks()[::DATE_TICK_STRIDE])
    axes.set_ylabel("Precipitation (mm/hr)")
    axes.legend()
    return figure


def training_figure(history: pd.DataFrame, metric: str, name: str) -> Figure:
    """A metric per epoch on the training and validation windows.

    Args:
        history: The saved training history, one row per epoch.
        metric: The Keras history key; its validation twin is ``val_<metric>``.
        name: The metric's name on the axis and in the legend.
    """
    figure = Figure(figsize=FIGURE_SIZE)
    axes = figure.subplots()
    # Against the row position (0 for the first epoch), as the notebook plotted Keras' lists.
    axes.plot(
        history[metric].to_numpy(), label=f"Training {name}", color=TRAINING_COLOUR, linestyle="-"
    )
    axes.plot(
        history[f"val_{metric}"].to_numpy(),
        label=f"Validation {name}",
        color=VALIDATION_COLOUR,
        linestyle="-",
    )
    axes.set_xlabel("Epochs")
    axes.set_ylabel(name)
    axes.legend()
    axes.grid(linestyle="--", alpha=0.7)
    return figure


def testing_figure(predictions: pd.DataFrame) -> Figure:
    """Predicted and actual class of the published window of consecutive test windows."""
    end = TEST_WINDOW_START + TEST_WINDOW_HOURS
    if len(predictions) < end:
        raise ValueError(
            f"The testing figure needs {end} test windows; the run has {len(predictions)}."
        )
    window = predictions.iloc[TEST_WINDOW_START:end]
    # Classes from bottom to top in intensity order.
    categories = [str(rainfall_class) for rainfall_class in RainfallClass]
    level = {category: position for position, category in enumerate(categories)}
    hours = range(TEST_WINDOW_HOURS)

    figure = Figure(figsize=TESTING_FIGURE_SIZE)
    axes = figure.subplots()
    axes.plot(
        hours, window["predicted"].map(level).to_numpy(), label="Predicted", color=PREDICTED_COLOUR
    )
    axes.plot(hours, window["actual"].map(level).to_numpy(), label="Actual", color=ACTUAL_COLOUR)
    axes.set(
        xlabel="Time (hr)",
        ylabel="Rainfall Category",
        yticks=range(len(categories)),
        yticklabels=categories,
    )
    axes.legend()
    axes.grid(linestyle="--")
    figure.tight_layout()
    return figure


if __name__ == "__main__":
    main()
