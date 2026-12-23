"""Schema of the YAML configuration, validated once when the file is loaded.

Classes follow the file from the top (``Settings``) down to its leaves, one model per
section, so a setting's YAML path is also its attribute path, for example
``settings.analysis.forecasting.lstm.epochs``. Every field is required. The weather
variables come from ``value_domain``.
"""

# Postponed annotations let a section name its subsections before they are defined.
from __future__ import annotations

from datetime import datetime
from pathlib import Path
from typing import Annotated, Any, Self

import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    PlainSerializer,
    PrivateAttr,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    model_validator,
)

from helpers.definitions.value_domain import WeatherVariable

PositiveInt = Annotated[StrictInt, Field(gt=0)]
PositiveFloat = Annotated[StrictFloat, Field(gt=0)]
OpenFraction = Annotated[StrictFloat, Field(gt=0, lt=1)]
# ECCC climate identifiers are digits and capital letters, for example 6153301 or 702S006.
ClimateId = Annotated[StrictStr, Field(pattern=r"^[0-9A-Z]+$")]
# NumPy, scikit-learn and Keras all accept seeds in [0, 2**32).
Seed = Annotated[StrictInt, Field(ge=0, lt=2**32)]


def _named_path(path: Path) -> Path:
    # An empty path is the working directory, which no path setting means: results would
    # land in the repository root and the store would be searched there.
    if path == Path("."):
        raise ValueError("must name a folder; an empty path or '.' is not accepted.")
    return path


def _whole_hour(value: object) -> datetime:
    # Text only: YAML turns an unquoted date, or date and time with seconds, into a date or
    # datetime object, and pydantic would read a date as its midnight and a number as seconds
    # since 1970. Unquoted "YYYY-MM-DD HH:MM" stays text in YAML, so it is accepted.
    if not isinstance(value, str):
        raise ValueError(f"write the hour as 'YYYY-MM-DD HH:MM', quoted; got {value!r}.")
    hour = datetime.fromisoformat(value)
    if hour.tzinfo is not None:
        raise ValueError("local standard time is written without a UTC offset.")
    if hour != hour.replace(minute=0, second=0, microsecond=0):
        raise ValueError(f"{value!r} is not a whole hour.")
    return hour


NamedPath = Annotated[Path, AfterValidator(_named_path)]
# Naive local standard time of the station, on the hour, written "YYYY-MM-DD HH:MM".
LocalHour = Annotated[
    datetime,
    BeforeValidator(_whole_hour),
    PlainSerializer(
        lambda hour: hour.isoformat(sep=" ", timespec="minutes"), return_type=str, when_used="json"
    ),
]


class StrictModel(BaseModel):
    """Base of every section: frozen, and unknown keys and non-finite numbers are refused."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


# --- top level -------------------------------------------------------------------------


class Settings(StrictModel):
    """The whole configuration file."""

    _config_path: Path | None = PrivateAttr(default=None)
    data: DataConfig
    preprocessing: PreprocessingConfig
    analysis: AnalysisConfig
    postprocessing: PostprocessingConfig

    @property
    def config_path(self) -> Path | None:
        """The file these settings were loaded from; None for an in-memory mapping."""
        return self._config_path

    @property
    def snapshot(self) -> dict[str, Any]:
        """A detached YAML-safe snapshot of every validated setting."""
        return self.model_dump(mode="json")


class DataConfig(StrictModel):
    """Which store, station and hours the record is read from."""

    store_path: NamedPath  # the research data store, relative to the working directory
    climate_id: ClimateId  # the station, as ECCC and the store identify it
    period: PeriodConfig


class PreprocessingConfig(StrictModel):
    """How the record is cleaned."""

    outlier_iqr_multiplier: PositiveFloat  # wet hours above Q3 + multiplier * IQR are removed


class PostprocessingConfig(StrictModel):
    """Where the results are saved."""

    save_path: NamedPath  # results root, relative to the working directory


# --- data ------------------------------------------------------------------------------


class PeriodConfig(StrictModel):
    """Hours analysed, in the station's local standard time."""

    start: LocalHour  # inclusive
    end: LocalHour  # exclusive

    @model_validator(mode="after")
    def ordered(self) -> Self:
        """Refuse a period without hours."""
        if self.end <= self.start:
            raise ValueError("period.end must be later than period.start.")
        return self


# --- analysis --------------------------------------------------------------------------


class AnalysisConfig(StrictModel):
    """Settings of the scientific stages."""

    weather_dependence: WeatherDependenceConfig
    forecasting: ForecastingConfig


class WeatherDependenceConfig(StrictModel):
    """Stage 03: the variables correlated and what counts as a strong pair."""

    variables: list[WeatherVariable] = Field(min_length=2)
    strong_correlation: OpenFraction  # |rho| above this is reported as a strong pair

    @model_validator(mode="after")
    def unique_variables(self) -> Self:
        """Refuse a variable listed twice."""
        if len(set(self.variables)) != len(self.variables):
            raise ValueError("variables must not repeat.")
        return self


# --- analysis.forecasting --------------------------------------------------------------


class ForecastingConfig(StrictModel):
    """Stages 05 to 09: the windows, their split, the seed and the classifiers."""

    sequence_length: PositiveInt  # hours of classes the models read
    held_out_fraction: OpenFraction  # last windows, split in half into validation and test
    random_state: Seed  # seeds network initialisation, shuffling, dropout and the forest
    lstm: NetworkConfig  # also the multivariate LSTM's epochs and batch size
    cnn: NetworkConfig
    random_forest: RandomForestConfig
    multivariate_lstm: MultivariateLstmConfig


class NetworkConfig(StrictModel):
    """Training schedule of a network."""

    enabled: StrictBool
    epochs: PositiveInt
    batch_size: PositiveInt


class RandomForestConfig(StrictModel):
    """Size of the random forest."""

    enabled: StrictBool
    n_estimators: PositiveInt


class MultivariateLstmConfig(StrictModel):
    """Whether stage 09 runs.

    It trains with the lstm section's epochs and batch size, so the two LSTMs differ only in
    what they read.
    """

    enabled: StrictBool


# --- loading ---------------------------------------------------------------------------


def from_mapping(mapping: object, config_path: str | Path | None = None) -> Settings:
    """Validate one complete configuration mapping, remembering where it came from."""
    if not isinstance(mapping, dict):
        raise ValueError("Configuration must be a YAML mapping.")
    settings = Settings.model_validate(mapping)
    settings._config_path = Path(config_path) if config_path is not None else None
    return settings


def load(path: str | Path) -> Settings:
    """Read one YAML file and return its validated settings."""
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path} (relative paths start at {Path.cwd()})."
        )
    with open(path, encoding="utf-8") as stream:
        return from_mapping(yaml.load(stream, Loader=_UniqueKeyLoader), path)


class _UniqueKeyLoader(yaml.SafeLoader):
    """YAML's safe loader, except that a repeated key is an error instead of the last one winning."""


def _mapping_without_repeated_keys(loader: _UniqueKeyLoader, node: yaml.MappingNode) -> dict:
    keys = [loader.construct_object(key) for key, _ in node.value]
    repeated = sorted({str(key) for key in keys if keys.count(key) > 1})
    if repeated:
        raise ValueError(f"Repeated configuration keys {repeated} at {node.start_mark}.")
    return loader.construct_mapping(node)


_UniqueKeyLoader.add_constructor(
    yaml.resolver.BaseResolver.DEFAULT_MAPPING_TAG, _mapping_without_repeated_keys
)
