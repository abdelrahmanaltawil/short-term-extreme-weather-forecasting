"""Scientific stages of the study and the records they return.

Each stage computes from the settings and earlier results and writes no file. The network
stages change process-wide state: they turn on TensorFlow's op determinism and reseed Python,
NumPy and TensorFlow (`neural_networks.make_deterministic`). A stage's record lists the tables
it saves (`tables()`, keyed by path inside the run folder) and the outcome scalars reported in
the run summary (`summary()`). The workflow collects the tables as stages finish,
so completed stages are saved even when a later one fails. Records defined elsewhere (the
input record, the weather dependence, the sequence dataset, the multivariate dataset) have
their table functions, and summary functions where they report one, here instead.
"""

import dataclasses
import logging
import math
from dataclasses import dataclass

import keras
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier

from helpers.analysis import neural_networks
from helpers.analysis.evaluation import ClassifierEvaluation, evaluate
from helpers.analysis.random_forest import train_random_forest
from helpers.analysis.record_statistics import (
    DescriptiveStatistics,
    StationarityTest,
    describe,
    stationarity,
)
from helpers.analysis.sequence_dataset import (
    SequenceDataset,
    Split,
    Windows,
    build_sequence_dataset,
)
from helpers.analysis.sigma_classification import class_frequency, sigma_limits
from helpers.analysis.weather_covariates import (
    COVARIATES,
    MultivariateDataset,
    build_multivariate_dataset,
    training_window_hours,
)
from helpers.analysis.weather_dependence import WeatherDependence, spearman_dependence
from helpers.definitions.config import (
    ForecastingConfig,
    NetworkConfig,
    RandomForestConfig,
    WeatherDependenceConfig,
)
from helpers.definitions.value_domain import (
    CLASS_COLUMN,
    PRECIPITATION_COLUMN,
    SIGMA_LEVELS,
    TIME_INDEX,
    CleanRecord,
    RainfallClass,
    RawRecord,
    RecordSeries,
    SigmaLimits,
    WeatherVariable,
    is_wet,
)

log = logging.getLogger("workflow.stages")

# Run-folder names of the classifier stages; each holds its model beside its tables.
LSTM_FOLDER = "06_lstm"
CNN_FOLDER = "07_cnn"
FOREST_FOLDER = "08_random_forest"
MULTIVARIATE_LSTM_FOLDER = "09_multivariate_lstm"
# Columns of a network's test predictions holding its probability of each class.
PROBABILITY_COLUMNS = {
    rainfall_class: f"probability_{rainfall_class.name.lower()}" for rainfall_class in RainfallClass
}


# ---------------------------------------------------------------------------------------------
# 01 input record
# ---------------------------------------------------------------------------------------------


def record_tables(raw: RawRecord, clean: CleanRecord) -> dict[str, pd.DataFrame]:
    """The analysed precipitation, the removed outliers and the period's hours without it."""
    return {
        "01_input_record/01_hourly_precipitation.csv": _precipitation_table(clean.hourly),
        "01_input_record/02_removed_outliers.csv": _precipitation_table(clean.removed_outliers),
        "01_input_record/03_missing_hours.csv": pd.DataFrame(
            {TIME_INDEX: raw.hourly.index[raw.precipitation.isna()]}
        ),
    }


def record_summary(raw: RawRecord, clean: CleanRecord) -> dict:
    """How many hours the period has, and how many were observed, wet, removed and analysed."""
    observed = raw.precipitation.notna()
    observed_times = raw.hourly.index[observed]
    return {
        "raw_hours": len(raw.hourly),
        "missing_precipitation_hours": int((~observed).sum()),
        "observed_hours": int(observed.sum()),
        "wet_hours": int(is_wet(raw.precipitation).sum()),
        "outlier_bound_mm": clean.outlier_bound_mm,
        "removed_outliers": len(clean.removed_outliers),
        "cleaned_hours": len(clean.hourly),
        "cleaned_wet_hours": int(is_wet(clean.precipitation).sum()),
        "first_observed_hour": observed_times[0].isoformat(),
        "last_observed_hour": observed_times[-1].isoformat(),
    }


def _precipitation_table(hourly: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            TIME_INDEX: hourly.index,
            PRECIPITATION_COLUMN: hourly[WeatherVariable.PRECIPITATION].to_numpy(),
        }
    )


# ---------------------------------------------------------------------------------------------
# 02 record statistics
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class RecordStatistics:
    """Stationarity of the analysed series and descriptive statistics before and after cleaning."""

    stationarity: dict[RecordSeries, StationarityTest]  # the cleaned hours and their wet hours
    descriptive: dict[RecordSeries, DescriptiveStatistics]  # every series

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "02_record_statistics/01_stationarity.csv": _series_table(self.stationarity),
            "02_record_statistics/02_descriptive_statistics.csv": _series_table(self.descriptive),
        }

    def summary(self) -> dict:
        return {
            "stationarity_p_value": {
                str(series): test.p_value for series, test in self.stationarity.items()
            },
            "descriptive_statistics": {
                str(series): {
                    name: _defined(value) for name, value in dataclasses.asdict(values).items()
                }
                for series, values in self.descriptive.items()
            },
        }


def describe_record(raw: RawRecord, clean: CleanRecord) -> RecordStatistics:
    """ADF tests of the cleaned hours and of their wet hours; statistics of the precipitation."""
    wet = clean.precipitation[is_wet(clean.precipitation)]
    log.info(
        "Testing stationarity of %s cleaned hours and %s wet hours", len(clean.hourly), len(wet)
    )
    return RecordStatistics(
        stationarity={
            RecordSeries.CLEANED: stationarity(clean.precipitation),
            RecordSeries.CLEANED_WET_HOURS: stationarity(wet),
        },
        descriptive={
            RecordSeries.RAW: describe(raw.precipitation),
            RecordSeries.RAW_WET_HOURS: describe(raw.precipitation[is_wet(raw.precipitation)]),
            RecordSeries.CLEANED: describe(clean.precipitation),
            RecordSeries.CLEANED_WET_HOURS: describe(wet),
        },
    )


def _series_table(results: dict) -> pd.DataFrame:
    """One row per series: its name, then the fields of its result."""
    return pd.DataFrame(
        [{"series": str(series)} | dataclasses.asdict(result) for series, result in results.items()]
    )


def _defined(value: float) -> float | None:
    """The value, or None where it is undefined (a statistic of too few hours)."""
    return None if math.isnan(value) else value


# ---------------------------------------------------------------------------------------------
# 03 weather dependence
# ---------------------------------------------------------------------------------------------


def assess_weather_dependence(
    raw: RawRecord, settings: WeatherDependenceConfig
) -> WeatherDependence:
    """Spearman correlations of the weather variables on the wet hours of the loaded record."""
    log.info("Correlating %s weather variables on the wet hours", len(settings.variables))
    return spearman_dependence(raw, settings.variables, settings.strong_correlation)


def dependence_tables(dependence: WeatherDependence) -> dict[str, pd.DataFrame]:
    """The correlations, each pair's overlapping hours, the strong pairs and the values used."""
    return {
        "03_weather_dependence/01_spearman_correlation.csv": _square_table(dependence.correlation),
        "03_weather_dependence/02_pair_counts.csv": _square_table(dependence.pair_counts),
        "03_weather_dependence/03_strong_pairs.csv": dependence.strong_pairs,
        "03_weather_dependence/04_wet_hour_variables.csv": dependence.wet_hours.reset_index(),
    }


def dependence_summary(dependence: WeatherDependence) -> dict:
    """Rows and variables correlated, the variables dropped and why, and the strong pairs."""
    return {
        "rows": dependence.rows,
        "variables": list(dependence.correlation.columns),
        "dropped_variables": {
            str(variable): str(reason) for variable, reason in dependence.dropped.items()
        },
        "strong_pairs": len(dependence.strong_pairs),
    }


def _square_table(matrix: pd.DataFrame) -> pd.DataFrame:
    return matrix.rename_axis("variable").reset_index()


# ---------------------------------------------------------------------------------------------
# 04 sigma classification
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SigmaClassification:
    """The sigma limits and the class of every cleaned hour.

    The hourly classes table has no precipitation column: join it with
    ``01_input_record/01_hourly_precipitation.csv`` on ``time``.
    """

    limits: SigmaLimits
    classes: pd.Series  # RainfallClass of each cleaned hour, indexed by time

    def tables(self) -> dict[str, pd.DataFrame]:
        return {
            "04_sigma_classification/01_sigma_limits.csv": pd.DataFrame(
                {"level": np.arange(1, SIGMA_LEVELS + 1), "limit_mm": self.limits.limits}
            ),
            "04_sigma_classification/02_hourly_classes.csv": pd.DataFrame(
                {
                    TIME_INDEX: self.classes.index,
                    CLASS_COLUMN: self.classes.astype(str).to_numpy(),
                }
            ),
            "04_sigma_classification/03_class_frequency.csv": class_frequency(self.classes),
        }

    def summary(self) -> dict:
        frequency = class_frequency(self.classes)
        return {
            "wet_mean_mm": self.limits.wet_mean,
            "wet_std_mm": self.limits.wet_std,
            "limits_mm": list(self.limits.limits),
            "hours": dict(zip(frequency[CLASS_COLUMN], frequency["hours"], strict=True)),
            "proportion": dict(zip(frequency[CLASS_COLUMN], frequency["proportion"], strict=True)),
        }


def classify_hours(clean: CleanRecord) -> SigmaClassification:
    """Sigma limits from the cleaned wet hours, and the class of every cleaned hour."""
    log.info("Classifying %s cleaned hours by their sigma limits", len(clean.hourly))
    limits = sigma_limits(clean.precipitation)
    return SigmaClassification(limits, limits.classify(clean.precipitation))


# ---------------------------------------------------------------------------------------------
# 05 sequence dataset
# ---------------------------------------------------------------------------------------------


def prepare_sequences(classes: pd.Series, settings: ForecastingConfig) -> SequenceDataset:
    """Windows of the hourly classes and their next class, split in time order."""
    log.info("Building %s-hour windows of the hourly classes", settings.sequence_length)
    return build_sequence_dataset(classes, settings.sequence_length, settings.held_out_fraction)


def sequence_tables(dataset: SequenceDataset) -> dict[str, pd.DataFrame]:
    """Split sizes with their target periods, and the class weights of the training targets."""
    classes = list(RainfallClass)
    train_samples = np.bincount(dataset.train.targets, minlength=len(classes))
    return {
        "05_sequence_dataset/01_split_sizes.csv": pd.DataFrame(
            [
                {
                    "split": str(split),
                    "samples": len(windows),
                    "first_target_time": windows.target_times[0],
                    "last_target_time": windows.target_times[-1],
                }
                for split, windows in dataset.splits.items()
            ]
        ),
        "05_sequence_dataset/02_class_weights.csv": pd.DataFrame(
            {
                CLASS_COLUMN: [str(rainfall_class) for rainfall_class in classes],
                "code": [rainfall_class.code for rainfall_class in classes],
                "train_samples": [train_samples[rainfall_class.code] for rainfall_class in classes],
                "weight": [
                    dataset.class_weights[rainfall_class.code] for rainfall_class in classes
                ],
            }
        ),
    }


def sequence_summary(dataset: SequenceDataset) -> dict:
    """How many windows each split holds."""
    return {"samples": {str(split): len(windows) for split, windows in dataset.splits.items()}}


# ---------------------------------------------------------------------------------------------
# 06 LSTM and 07 CNN
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class NetworkResult:
    """A trained network, its training history and its test-split predictions and scores."""

    folder: str
    model: keras.Model
    history: pd.DataFrame
    probabilities: np.ndarray  # test windows x class codes
    evaluation: ClassifierEvaluation

    def tables(self) -> dict[str, pd.DataFrame]:
        probabilities = {
            column: self.probabilities[:, rainfall_class.code]
            for rainfall_class, column in PROBABILITY_COLUMNS.items()
        }
        predictions = self.evaluation.predictions.assign(**probabilities)
        return {
            f"{self.folder}/01_training_history.csv": self.history,
            **_evaluation_tables(self.folder, predictions, self.evaluation),
        }

    def summary(self) -> dict:
        return {"epochs": len(self.history), **_scores(self.evaluation)}


def train_lstm(
    dataset: SequenceDataset, settings: NetworkConfig, random_state: int
) -> NetworkResult:
    """The published LSTM, seeded, trained and scored on the test windows."""
    log.info("Training the LSTM: %s epochs, batch size %s", settings.epochs, settings.batch_size)
    neural_networks.make_deterministic(random_state)
    model = neural_networks.build_lstm(dataset.sequence_length)
    return _fit_and_score(LSTM_FOLDER, model, dataset, settings)


def train_cnn(
    dataset: SequenceDataset, settings: NetworkConfig, random_state: int
) -> NetworkResult:
    """The 1-D CNN, seeded, trained and scored on the test windows."""
    log.info("Training the CNN: %s epochs, batch size %s", settings.epochs, settings.batch_size)
    neural_networks.make_deterministic(random_state)
    model = neural_networks.build_cnn(dataset.sequence_length)
    return _fit_and_score(CNN_FOLDER, model, dataset, settings)


def _fit_and_score(
    folder: str, model: keras.Model, dataset: SequenceDataset, settings: NetworkConfig
) -> NetworkResult:
    history = neural_networks.train_network(model, dataset, settings.epochs, settings.batch_size)
    probabilities = neural_networks.predict_probabilities(model, dataset.test)
    return _scored(folder, model, history, probabilities, dataset.test)


# ---------------------------------------------------------------------------------------------
# 08 random forest
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class ForestResult:
    """A fitted random forest and its test-split predictions and scores, saved in FOREST_FOLDER."""

    model: RandomForestClassifier
    evaluation: ClassifierEvaluation

    def tables(self) -> dict[str, pd.DataFrame]:
        # Numbered like the network folders, so a file name means the same in every model.
        return _evaluation_tables(FOREST_FOLDER, self.evaluation.predictions, self.evaluation)

    def summary(self) -> dict:
        return _scores(self.evaluation)


def fit_random_forest(
    dataset: SequenceDataset, settings: RandomForestConfig, random_state: int
) -> ForestResult:
    """The class-balanced random forest, fitted on the training windows and scored on the test."""
    log.info("Fitting the random forest: %s trees", settings.n_estimators)
    model = train_random_forest(dataset, settings.n_estimators, random_state)
    evaluation = evaluate(model.predict(dataset.test.inputs), dataset.test)
    log.info(
        "%s test accuracy %.4f, macro F1 %.4f",
        FOREST_FOLDER,
        evaluation.accuracy,
        evaluation.macro_f1,
    )
    return ForestResult(model, evaluation)


# ---------------------------------------------------------------------------------------------
# 09 multivariate LSTM
# ---------------------------------------------------------------------------------------------


def prepare_multivariate_dataset(
    clean: CleanRecord, dataset: SequenceDataset
) -> MultivariateDataset:
    """The covariates of the hours the class windows were cut from, scaled on the training hours."""
    log.info(
        "Standardising %s on the %s hours the training windows read",
        ", ".join(COVARIATES),
        training_window_hours(dataset),
    )
    return build_multivariate_dataset(clean.hourly, dataset)


def multivariate_dataset_tables(dataset: MultivariateDataset) -> dict[str, pd.DataFrame]:
    """The covariates' scaling, the windows that read a filled value, and the hourly covariates."""
    imputed = []
    for split, class_windows in dataset.classes.splits.items():
        counts = dataset.windows_with_imputed_hours(split)
        for covariate, count in zip(COVARIATES, counts, strict=True):
            imputed.append(
                {
                    "split": str(split),
                    "covariate": str(covariate),
                    "windows": len(class_windows),
                    "windows_with_imputed_hours": int(count),
                }
            )
    return {
        f"{MULTIVARIATE_LSTM_FOLDER}/05_covariate_scaling.csv": pd.DataFrame(
            [
                dataclasses.asdict(scale) | {"covariate": str(scale.covariate)}
                for scale in dataset.scales
            ]
        ),
        f"{MULTIVARIATE_LSTM_FOLDER}/06_imputed_covariates.csv": pd.DataFrame(imputed),
        f"{MULTIVARIATE_LSTM_FOLDER}/07_hourly_covariates.csv": dataset.hourly.reset_index(),
    }


def train_multivariate_lstm(
    dataset: MultivariateDataset, settings: NetworkConfig, random_state: int
) -> NetworkResult:
    """The LSTM reading the weather covariates too, seeded, trained and scored on the test windows.

    `settings` are the LSTM's, so the two LSTMs differ only in what they read.
    """
    log.info(
        "Training the multivariate LSTM: %s epochs, batch size %s",
        settings.epochs,
        settings.batch_size,
    )
    neural_networks.make_deterministic(random_state)
    model = neural_networks.build_multivariate_lstm(dataset.classes.sequence_length)
    history = neural_networks.train_multivariate_network(
        model, dataset, settings.epochs, settings.batch_size
    )
    probabilities = neural_networks.predict_multivariate_probabilities(model, dataset, Split.TEST)
    return _scored(MULTIVARIATE_LSTM_FOLDER, model, history, probabilities, dataset.classes.test)


# ---------------------------------------------------------------------------------------------
# shared by the classifier stages
# ---------------------------------------------------------------------------------------------


def _scored(
    folder: str,
    model: keras.Model,
    history: pd.DataFrame,
    probabilities: np.ndarray,
    test: Windows,
) -> NetworkResult:
    evaluation = evaluate(np.argmax(probabilities, axis=1), test)
    log.info(
        "%s test accuracy %.4f, macro F1 %.4f", folder, evaluation.accuracy, evaluation.macro_f1
    )
    return NetworkResult(folder, model, history, probabilities, evaluation)


def _evaluation_tables(
    folder: str, predictions: pd.DataFrame, evaluation: ClassifierEvaluation
) -> dict[str, pd.DataFrame]:
    return {
        f"{folder}/02_test_predictions.csv": predictions,
        f"{folder}/03_confusion_matrix.csv": evaluation.confusion_matrix,
        f"{folder}/04_classification_report.csv": evaluation.report,
    }


def _scores(evaluation: ClassifierEvaluation) -> dict:
    report = evaluation.report.set_index(CLASS_COLUMN)
    return {
        "accuracy": evaluation.accuracy,
        "macro_f1": evaluation.macro_f1,
        "recall": {
            str(rainfall_class): float(report.loc[str(rainfall_class), "recall"])
            for rainfall_class in RainfallClass
        },
    }
