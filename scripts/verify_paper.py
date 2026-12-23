"""Check the published data numbers against a completed workflow run.

The claims are numbers the original notebooks printed that the data pipeline decides: the
record, the outlier bound, the class proportions and the stationarity tests of the IEEE RTSI
2025 paper's notebook (3sigma-str.ipynb, removed from the tree; git history keeps it at commit
5fe87ef) and, labelled as such, the random forest's test report
printed by the multivariate project's notebook, which is not part of the paper. The published
LSTM came from an unseeded run, so its scores are not claims. Each value is read from the run's
saved tables and summary and printed as the notebook printed it; nothing is recomputed.

Prints one [PASS]/[FAIL] line per claim with the run's value and exits with status 1 if any
claim fails. A run without the random forest skips the forest's claims and still checks the
paper's. PAPER_RUN selects the run folder (absolute, or relative to the working directory); it
must have completed.

Usage:
    PAPER_RUN="data/results/<run folder>" python scripts/verify_paper.py
"""

import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from helpers import run_support
from helpers.definitions.value_domain import CLASS_COLUMN, RainfallClass, RecordSeries

# statsmodels releases print this p-value differently in its last digits: the notebook
# printed 2.076349431611963e-14, statsmodels 0.14.6 gives 2.0763494316117454e-14.
WET_HOURS_P_VALUE_TOLERANCE = 1e-6
PAPER_CLAIMS = "IEEE RTSI 2025 paper (3sigma-str.ipynb at commit 5fe87ef)"
FOREST_CLAIMS = "Multivariate project's notebook, not the paper: random forest test report"


@dataclass(frozen=True)
class Claim:
    """A published number and the run's value, both as text."""

    description: str
    expected: str
    observed: str
    holds: bool

    def report_line(self) -> str:
        """The verdict, the run's value and the published one, on one line."""
        verdict = "PASS" if self.holds else "FAIL"
        return f"[{verdict}] {self.description}: {self.observed} (expected {self.expected})"


def printed(description: str, expected: str, value: float, format_spec: str) -> Claim:
    """A claim that holds when the run's value prints as the notebook printed it.

    Args:
        description: What the number is.
        expected: The number as the notebook printed it.
        value: The run's value.
        format_spec: How the notebook printed it: ``""`` for ``print()``, ``".6f"`` for
            ``describe()`` and ``value_counts()``, ``".2f"`` for ``classification_report``.
    """
    observed = format(value, format_spec)
    return Claim(description, expected, observed, observed == expected)


def close(description: str, expected: float, value: float, relative_tolerance: float) -> Claim:
    """A claim that holds when the run's value is within a relative tolerance of the number."""
    return Claim(
        description,
        f"{expected} within a relative {relative_tolerance:g}",
        str(value),
        math.isclose(value, expected, rel_tol=relative_tolerance),
    )


def main() -> None:
    """Check the published numbers against a saved run and fail on any discrepancy."""
    if "PAPER_RUN" not in os.environ:
        raise SystemExit("Set PAPER_RUN to a completed workflow run folder (paper/REPRODUCE.md).")
    run_dir = Path(os.environ["PAPER_RUN"])
    settings = run_support.completed_run_settings(run_dir)
    groups = {PAPER_CLAIMS: paper_claims(run_dir)}
    if settings.analysis.forecasting.random_forest.enabled:
        groups[FOREST_CLAIMS] = forest_report_claims(run_dir)
    claims = [claim for group in groups.values() for claim in group]
    for heading, group in groups.items():
        print(heading)
        for claim in group:
            print(claim.report_line())
    if FOREST_CLAIMS not in groups:
        print(f"{FOREST_CLAIMS}\nskipped: the run did not fit the random forest")
    failed = sum(not claim.holds for claim in claims)
    print(f"\n{failed} of {len(claims)} claims FAILED" if failed else "\nALL PASS")
    if failed:
        raise SystemExit(1)


def paper_claims(run_dir: Path) -> list[Claim]:
    """The record, the cleaning, the class proportions and the stationarity tests."""
    record = run_support.read_summary(run_dir)["input_record"]
    statistics = run_support.read_table(
        run_dir, "02_record_statistics/02_descriptive_statistics.csv"
    )
    # Rows as dicts keep each column's type: the count stays an integer.
    raw_wet = statistics.set_index("series").to_dict("index")[RecordSeries.RAW_WET_HOURS]
    stationarity = run_support.read_table(run_dir, "02_record_statistics/01_stationarity.csv")
    p_value = stationarity.set_index("series")["p_value"]
    frequency = run_support.read_table(run_dir, "04_sigma_classification/03_class_frequency.csv")
    proportion = frequency.set_index(CLASS_COLUMN)["proportion"]
    published_proportions = {
        RainfallClass.NO_RAINFALL: "0.918621",
        RainfallClass.ONE_SIGMA: "0.074736",
        RainfallClass.TWO_SIGMA: "0.003630",
        RainfallClass.THREE_SIGMA: "0.003013",
    }
    return [
        printed("observed precipitation hours", "87617", record["observed_hours"], "d"),
        # describe() of the wet hours before cleaning, printed to six decimals.
        printed("wet hours before cleaning", "7132", raw_wet["count"], "d"),
        printed("wet hours before cleaning: mean [mm]", "1.207249", raw_wet["mean"], ".6f"),
        printed(
            "wet hours before cleaning: standard deviation [mm]", "2.067983", raw_wet["std"], ".6f"
        ),
        printed("wet hours before cleaning: maximum [mm]", "48.800000", raw_wet["max"], ".6f"),
        printed("outlier bound [mm]", "33.2", record["outlier_bound_mm"], ""),
        printed("outliers removed", "2", record["removed_outliers"], "d"),
        *(
            printed(
                f"proportion of {rainfall_class} hours", expected, proportion[rainfall_class], ".6f"
            )
            for rainfall_class, expected in published_proportions.items()
        ),
        printed("ADF p-value, all cleaned hours", "0.0", p_value[RecordSeries.CLEANED], ""),
        close(
            "ADF p-value, cleaned wet hours",
            2.076349431611963e-14,
            p_value[RecordSeries.CLEANED_WET_HOURS],
            WET_HOURS_P_VALUE_TOLERANCE,
        ),
    ]


def forest_report_claims(run_dir: Path) -> list[Claim]:
    """Accuracy, recall and support of the random forest on the test windows."""
    forest = run_support.read_summary(run_dir)["random_forest"]
    report = run_support.read_table(run_dir, "08_random_forest/04_classification_report.csv")
    scores = report.set_index(CLASS_COLUMN).to_dict("index")
    # classification_report printed two decimals, classes in their alphabetical code order.
    published = (  # class, recall, support
        (RainfallClass.ONE_SIGMA, "0.38", "641"),
        (RainfallClass.TWO_SIGMA, "0.26", "27"),
        (RainfallClass.THREE_SIGMA, "0.06", "35"),
        (RainfallClass.NO_RAINFALL, "0.94", "8056"),
    )
    claims = [
        printed(
            "random forest accuracy (the report printed 0.90)", "0.8962", forest["accuracy"], ".4f"
        )
    ]
    for rainfall_class, recall, support in published:
        class_scores = scores[rainfall_class]
        claims.append(
            printed(
                f"random forest recall of {rainfall_class}", recall, class_scores["recall"], ".2f"
            )
        )
        claims.append(
            printed(
                f"random forest support of {rainfall_class}", support, class_scores["support"], "d"
            )
        )
    return claims


if __name__ == "__main__":
    main()
