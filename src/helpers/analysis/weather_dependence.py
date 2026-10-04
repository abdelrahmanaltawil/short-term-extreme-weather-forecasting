"""Spearman rank dependence between the weather variables during wet hours.

Ported from the R analysis of the multivariate project (``Untitled.R``): the rows are the
wet hours of the record as loaded, before outlier removal; variables that are missing or
constant in every such hour are dropped, then hours missing every remaining variable; each
pair is correlated on the hours where both are observed (R's ``pairwise.complete.obs``).
"""

from dataclasses import dataclass
from enum import StrEnum

import pandas as pd

from helpers.definitions.value_domain import RawRecord, WeatherVariable, is_wet


class ScreeningReason(StrEnum):
    """Why a variable cannot enter the correlation matrix."""

    ALL_MISSING = "all missing"
    CONSTANT = "constant"


@dataclass(frozen=True)
class WeatherDependence:
    """The hours and variables correlated, their correlations, overlaps and strong pairs.

    `wet_hours` holds the values correlated: one row per hour used (indexed by time), one
    column per kept variable in matrix order. `correlation` and `pair_counts` are square,
    indexed and labelled by variable name. A pair with no hour in common has an undefined
    (NaN) correlation and no strong pair.
    """

    wet_hours: pd.DataFrame
    correlation: pd.DataFrame
    pair_counts: pd.DataFrame
    strong_pairs: pd.DataFrame  # first, second, rho, overlapping_hours; matrix order
    dropped: dict[WeatherVariable, ScreeningReason]

    @property
    def rows(self) -> int:
        """Hours correlated: wet hours with at least one kept variable observed."""
        return len(self.wet_hours)


def spearman_dependence(
    record: RawRecord, variables: list[WeatherVariable], strong_correlation: float
) -> WeatherDependence:
    """Spearman correlations of the variables on the wet hours of the loaded record.

    Args:
        record: The record before cleaning; its wet hours are the rows.
        variables: The variables to correlate, in matrix order.
        strong_correlation: Pairs with |rho| above this are strong.

    Returns:
        The hours and values correlated, the correlation matrix, overlap counts, strong
        pairs and dropped variables.
    """
    wet = record.hourly[is_wet(record.precipitation)]
    selected = wet[[variable.value for variable in variables]]
    dropped = {}
    for variable in variables:
        values = selected[variable.value].dropna()
        if values.empty:
            dropped[variable] = ScreeningReason.ALL_MISSING
        elif values.nunique() == 1:
            dropped[variable] = ScreeningReason.CONSTANT
    kept = selected.drop(columns=[variable.value for variable in dropped])
    kept = kept.dropna(how="all")
    if kept.shape[1] < 2:
        raise ValueError("Fewer than two variables vary during the wet hours.")
    correlation = kept.corr(method="spearman")
    observed = kept.notna().astype(int)
    pair_counts = observed.T @ observed
    names = list(correlation.columns)
    strong = [
        (first, second, correlation.loc[first, second], pair_counts.loc[first, second])
        for i, first in enumerate(names)
        for second in names[i + 1 :]
        if abs(correlation.loc[first, second]) > strong_correlation
    ]
    return WeatherDependence(
        wet_hours=kept,
        correlation=correlation,
        pair_counts=pair_counts,
        strong_pairs=pd.DataFrame(strong, columns=["first", "second", "rho", "overlapping_hours"]),
        dropped=dropped,
    )
