"""The 3-sigma transformation: limits from the wet hours, and how often each class occurs."""

import pandas as pd

from helpers.definitions.value_domain import CLASS_COLUMN, RainfallClass, SigmaLimits, is_wet


def sigma_limits(precipitation: pd.Series) -> SigmaLimits:
    """Mean and sample standard deviation of the wet hours, which set the class limits.

    Raises:
        ValueError: Fewer than two wet hours, so the standard deviation is undefined.
    """
    wet = precipitation[is_wet(precipitation)]
    if len(wet) < 2:
        raise ValueError("The sigma limits need at least two wet hours.")
    return SigmaLimits(wet_mean=float(wet.mean()), wet_std=float(wet.std()))


def class_frequency(classes: pd.Series) -> pd.DataFrame:
    """Hours and proportion of hours in each rainfall class, in intensity order."""
    hours = classes.value_counts().reindex(list(RainfallClass), fill_value=0)
    return pd.DataFrame(
        {
            CLASS_COLUMN: [str(rainfall_class) for rainfall_class in RainfallClass],
            "hours": hours.to_numpy(),
            "proportion": hours.to_numpy() / hours.sum(),
        }
    )
