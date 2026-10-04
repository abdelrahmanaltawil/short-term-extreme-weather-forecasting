"""Scientific stages: record statistics, weather dependence, sigma classes, sequences, models.

Hand computations and scikit-learn / statsmodels / pandas are the references. The synthetic
record is loaded through the production loader from the fake store.
"""

import math
import sys
from pathlib import Path

import keras
import numpy as np
import pandas as pd
import pytest
import research_store
import yaml
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.utils.class_weight import compute_class_weight
from statsmodels.tsa.stattools import adfuller

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import preprocessing
from helpers import stages
from helpers.analysis import neural_networks
from helpers.analysis.evaluation import evaluate
from helpers.analysis.record_statistics import describe
from helpers.analysis.sequence_dataset import Split, Windows, build_sequence_dataset
from helpers.analysis.sigma_classification import class_frequency, sigma_limits
from helpers.analysis.weather_covariates import (
    COVARIATE_CHANNELS,
    COVARIATES,
    CovariateScale,
    build_multivariate_dataset,
    covariate_channels,
)
from helpers.analysis.weather_dependence import ScreeningReason, spearman_dependence
from helpers.definitions import config
from helpers.definitions.value_domain import (
    TIME_INDEX,
    RainfallClass,
    RawRecord,
    RecordSeries,
    RecordSources,
    StoreSnapshot,
    WeatherVariable,
    is_wet,
)
from tests.fake_store import OUTLIER_HOUR, SYNTHETIC_PERIOD

SHIPPED_CONFIG = Path(__file__).resolve().parents[1] / "data/inputs/config/config.yaml"
PUBLISHED_MULTIPLIER = 29.0
SEQUENCE_LENGTH = 8
HELD_OUT_FRACTION = 0.2
RANDOM_STATE = 42
SMALL_NETWORK = config.NetworkConfig(enabled=True, epochs=1, batch_size=256)
SMALL_FOREST = config.RandomForestConfig(enabled=True, n_estimators=5)
# The published architectures read 32-hour windows.
PUBLISHED_SEQUENCE_LENGTH = 32
LSTM_PARAMETERS, CNN_PARAMETERS = 30_808, 17_028
MULTIVARIATE_LSTM_PARAMETERS = 32_008
TEMPERATURE, DEW_POINT = WeatherVariable.TEMPERATURE, WeatherVariable.DEW_POINT_TEMPERATURE
PRECIPITATION, WIND_SPEED = WeatherVariable.PRECIPITATION, WeatherVariable.WIND_SPEED
HUMIDEX, WIND_CHILL = WeatherVariable.HUMIDEX, WeatherVariable.WIND_CHILL
VISIBILITY, PRESSURE = WeatherVariable.VISIBILITY, WeatherVariable.STATION_PRESSURE
HUMIDITY = WeatherVariable.RELATIVE_HUMIDITY
# Temperature, humidity and pressure far outside the synthetic record's, so writing them into
# an hour changes every value of that hour.
OUTLYING_COVARIATES = [50.0, 1.0, 105.0]


def forecasting_settings() -> config.ForecastingConfig:
    mapping = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))
    forecasting = mapping["analysis"]["forecasting"]
    forecasting.update(sequence_length=SEQUENCE_LENGTH, held_out_fraction=HELD_OUT_FRACTION)
    return config.from_mapping(mapping).analysis.forecasting


def record_sources() -> RecordSources:
    return RecordSources(
        observations=StoreSnapshot("eccc_climate_hourly_observations", "snap_observations"),
        precipitation=StoreSnapshot("eccc_hly01_observations", "snap_precipitation"),
        climate_stations=StoreSnapshot("eccc_station_inventory", "snap_stations"),
        timezone_name="America/Toronto",
        utc_offset_hours=-5.0,
    )


@pytest.fixture(scope="module")
def records(synthetic, tmp_path_factory):
    """The synthetic record as loaded, and as cleaned with the published multiplier."""
    mapping = yaml.safe_load(SHIPPED_CONFIG.read_text(encoding="utf-8"))
    mapping["data"]["store_path"] = str(tmp_path_factory.mktemp("store"))
    mapping["data"]["period"] = dict(zip(("start", "end"), SYNTHETIC_PERIOD, strict=True))
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(research_store, "load", synthetic.store().load)
        raw = preprocessing.load_record(config.from_mapping(mapping).data)
    return raw, preprocessing.clean_record(raw, PUBLISHED_MULTIPLIER)


@pytest.fixture(scope="module")
def sigma(records):
    _, clean = records
    return stages.classify_hours(clean)


@pytest.fixture(scope="module")
def dataset(sigma):
    return stages.prepare_sequences(sigma.classes, forecasting_settings())


# --- 01 input record ----------------------------------------------------------------------------


def test_input_summary_counts_the_hours_of_the_period(records, synthetic):
    raw, clean = records
    precipitation = synthetic.precipitation.reindex(synthetic.period_hours())
    observed = precipitation.dropna()

    summary = stages.record_summary(raw, clean)

    assert summary == {
        "raw_hours": len(precipitation),
        "missing_precipitation_hours": int(precipitation.isna().sum()),
        "observed_hours": len(observed),
        "wet_hours": int((observed > 0).sum()),
        "outlier_bound_mm": clean.outlier_bound_mm,
        "removed_outliers": 1,
        "cleaned_hours": len(observed) - 1,
        "cleaned_wet_hours": int((observed > 0).sum()) - 1,
        "first_observed_hour": observed.index[0].isoformat(),
        "last_observed_hour": observed.index[-1].isoformat(),
    }


def test_input_tables_list_the_analysed_removed_and_missing_hours(records):
    raw, clean = records

    tables = stages.record_tables(raw, clean)

    analysed = tables["01_input_record/01_hourly_precipitation.csv"]
    assert list(analysed.columns) == [TIME_INDEX, "precipitation_mm"]
    assert analysed["precipitation_mm"].tolist() == clean.precipitation.tolist()
    removed = tables["01_input_record/02_removed_outliers.csv"]
    assert removed[TIME_INDEX].tolist() == [OUTLIER_HOUR]
    missing = tables["01_input_record/03_missing_hours.csv"]
    assert missing[TIME_INDEX].tolist() == raw.hourly.index[raw.precipitation.isna()].tolist()


# --- 02 record statistics -----------------------------------------------------------------------


def test_stationarity_is_statsmodels_adf_of_the_cleaned_hours_and_their_wet_hours(records):
    raw, clean = records
    wet = clean.precipitation[is_wet(clean.precipitation)]

    tests = stages.describe_record(raw, clean).stationarity

    for series, values in (
        (RecordSeries.CLEANED, clean.precipitation),
        (RecordSeries.CLEANED_WET_HOURS, wet),
    ):
        statistic, p_value, lags, observations, critical, _ = adfuller(values)
        result = tests[series]
        assert (result.statistic, result.p_value) == (statistic, p_value)
        assert (result.used_lags, result.n_observations) == (lags, observations)
        assert (result.critical_1pct, result.critical_5pct, result.critical_10pct) == (
            critical["1%"],
            critical["5%"],
            critical["10%"],
        )


def test_descriptive_statistics_describe_each_series_before_and_after_cleaning(records):
    raw, clean = records
    series = {
        RecordSeries.RAW: raw.precipitation,
        RecordSeries.RAW_WET_HOURS: raw.precipitation[is_wet(raw.precipitation)],
        RecordSeries.CLEANED: clean.precipitation,
        RecordSeries.CLEANED_WET_HOURS: clean.precipitation[is_wet(clean.precipitation)],
    }

    descriptive = stages.describe_record(raw, clean).descriptive

    for name, values in series.items():
        reference = values.describe()
        result = descriptive[name]
        assert result.count == reference["count"]
        assert (result.mean, result.std, result.max) == (
            reference["mean"],
            reference["std"],
            reference["max"],
        )
        assert (result.q25, result.median, result.q75) == (
            reference["25%"],
            reference["50%"],
            reference["75%"],
        )


def test_descriptive_statistics_exclude_missing_hours():
    statistics = describe(pd.Series([1.0, np.nan, 3.0]))

    assert (statistics.count, statistics.mean) == (2, 2.0)


def test_undefined_statistics_are_reported_as_none(records):
    raw, clean = records
    statistics = stages.describe_record(raw, clean)
    single = stages.RecordStatistics(
        stationarity=statistics.stationarity,
        descriptive={RecordSeries.RAW: describe(pd.Series([2.5]))},
    )

    summary = single.summary()["descriptive_statistics"]["raw"]

    assert summary["std"] is None
    assert summary["mean"] == 2.5


def test_statistics_tables_have_one_row_per_series(records):
    raw, clean = records

    tables = stages.describe_record(raw, clean).tables()

    assert tables["02_record_statistics/01_stationarity.csv"]["series"].tolist() == [
        "cleaned",
        "cleaned_wet_hours",
    ]
    assert tables["02_record_statistics/02_descriptive_statistics.csv"]["series"].tolist() == [
        "raw",
        "raw_wet_hours",
        "cleaned",
        "cleaned_wet_hours",
    ]


# --- 03 weather dependence ----------------------------------------------------------------------


def dependence_record() -> RawRecord:
    """Five wet hours to correlate by hand, two dry hours and one without precipitation."""
    nan = np.nan
    columns = {
        PRECIPITATION: [0.2, 0.5, 0.1, 2.0, 1.0, 0.0, 0.0, nan],
        TEMPERATURE: [3.0, 1.0, 2.0, 5.0, 4.0, 9.0, 8.0, 7.0],
        DEW_POINT: [1.0, nan, 3.0, 2.0, 4.0, 0.0, 0.0, 0.0],
        WIND_SPEED: [10.0, 10.0, 20.0, 30.0, 0.0, 5.0, 5.0, 5.0],
        HUMIDEX: [25.0, 27.0, nan, nan, nan, 20.0, nan, nan],  # only in warm hours ...
        WIND_CHILL: [nan, nan, nan, -8.0, -5.0, nan, -2.0, nan],  # ... and only in cold ones
        VISIBILITY: [nan] * 8,
        PRESSURE: [100.0] * 5 + [99.0, 101.0, 98.0],  # constant while it rains
    }
    index = pd.date_range("2020-01-01 01:00", periods=8, freq="h", name=TIME_INDEX)
    frame = pd.DataFrame({str(name): values for name, values in columns.items()}, index=index)
    return RawRecord(frame, record_sources())


DEPENDENCE_VARIABLES = [
    TEMPERATURE,
    DEW_POINT,
    PRECIPITATION,
    WIND_SPEED,
    VISIBILITY,
    PRESSURE,
    HUMIDEX,
    WIND_CHILL,
]


@pytest.fixture(scope="module")
def dependence():
    return spearman_dependence(dependence_record(), DEPENDENCE_VARIABLES, 0.6)


def test_spearman_rho_without_ties_is_one_minus_six_sum_d_squared(dependence):
    # Ranks over the five wet hours: temperature 3 1 2 5 4, precipitation 2 3 1 5 4.
    d_squared = (3 - 2) ** 2 + (1 - 3) ** 2 + (2 - 1) ** 2 + (5 - 5) ** 2 + (4 - 4) ** 2
    rho = 1 - 6 * d_squared / (5 * (5**2 - 1))

    assert dependence.correlation.loc[TEMPERATURE, PRECIPITATION] == pytest.approx(rho, abs=1e-12)


def test_spearman_rho_uses_the_hours_both_variables_observed(dependence):
    # Dew point is missing in the second hour: ranks over the other four, dew point 1 3 2 4,
    # precipitation 2 1 4 3.
    d_squared = (1 - 2) ** 2 + (3 - 1) ** 2 + (2 - 4) ** 2 + (4 - 3) ** 2
    rho = 1 - 6 * d_squared / (4 * (4**2 - 1))

    assert dependence.correlation.loc[DEW_POINT, PRECIPITATION] == pytest.approx(rho, abs=1e-12)
    assert dependence.pair_counts.loc[DEW_POINT, PRECIPITATION] == 4


def test_tied_values_share_their_average_rank(dependence):
    # Wind speed 10 10 20 30 0 ranks 2.5 2.5 4 5 1; rho is the correlation of the ranks.
    wind_ranks = [2.5, 2.5, 4.0, 5.0, 1.0]
    precipitation_ranks = [2.0, 3.0, 1.0, 5.0, 4.0]
    rho = np.corrcoef(wind_ranks, precipitation_ranks)[0, 1]

    assert dependence.correlation.loc[WIND_SPEED, PRECIPITATION] == pytest.approx(rho, abs=1e-12)


def test_variables_never_observed_together_have_no_correlation(dependence):
    assert math.isnan(dependence.correlation.loc[HUMIDEX, WIND_CHILL])
    assert dependence.pair_counts.loc[HUMIDEX, WIND_CHILL] == 0


def test_the_matrices_are_symmetric_over_the_kept_variables_in_configured_order(dependence):
    kept = [TEMPERATURE, DEW_POINT, PRECIPITATION, WIND_SPEED, HUMIDEX, WIND_CHILL]

    assert list(dependence.correlation.columns) == kept
    assert list(dependence.correlation.index) == kept
    pd.testing.assert_frame_equal(dependence.correlation, dependence.correlation.T)
    pd.testing.assert_frame_equal(dependence.pair_counts, dependence.pair_counts.T)


def test_pair_counts_on_the_diagonal_are_the_hours_each_variable_was_observed(dependence):
    diagonal = {name: dependence.pair_counts.loc[name, name] for name in dependence.pair_counts}

    assert diagonal == {
        TEMPERATURE: 5,
        DEW_POINT: 4,
        PRECIPITATION: 5,
        WIND_SPEED: 5,
        HUMIDEX: 2,
        WIND_CHILL: 2,
    }


def test_variables_missing_or_constant_in_every_wet_hour_are_dropped(dependence):
    assert dependence.dropped == {
        VISIBILITY: ScreeningReason.ALL_MISSING,
        PRESSURE: ScreeningReason.CONSTANT,
    }


def test_rows_are_the_wet_hours(dependence):
    assert dependence.rows == 5
    assert dependence.wet_hours.index.equals(dependence_record().hourly.index[:5])


def test_wet_hours_missing_every_kept_variable_are_not_rows():
    # The third wet hour has neither humidex nor wind chill.
    result = spearman_dependence(dependence_record(), [HUMIDEX, WIND_CHILL], 0.6)

    assert result.rows == 4


def test_fewer_than_two_varying_variables_cannot_be_correlated():
    with pytest.raises(ValueError, match="Fewer than two variables vary"):
        spearman_dependence(dependence_record(), [TEMPERATURE, VISIBILITY, PRESSURE], 0.6)


def test_strong_pairs_are_each_pair_above_the_threshold_once_in_matrix_order(dependence):
    # Humidex and wind chill each overlap the others in two hours, where rho is +-1.
    strong = dependence.strong_pairs

    assert list(zip(strong["first"], strong["second"], strict=True)) == [
        (TEMPERATURE, PRECIPITATION),
        (TEMPERATURE, HUMIDEX),
        (TEMPERATURE, WIND_CHILL),
        (DEW_POINT, WIND_CHILL),
        (PRECIPITATION, HUMIDEX),
        (PRECIPITATION, WIND_CHILL),
        (WIND_SPEED, WIND_CHILL),
    ]
    assert strong["overlapping_hours"].tolist() == [5, 2, 2, 2, 2, 2, 2]
    assert strong["rho"].tolist() == pytest.approx([0.7, -1.0, -1.0, 1.0, 1.0, -1.0, -1.0])


def test_dependence_tables_hold_the_matrices_and_the_values_correlated(dependence):
    tables = stages.dependence_tables(dependence)

    correlation = tables["03_weather_dependence/01_spearman_correlation.csv"]
    assert correlation["variable"].tolist() == list(dependence.correlation.columns)
    values = tables["03_weather_dependence/04_wet_hour_variables.csv"]
    assert list(values.columns) == [TIME_INDEX, *dependence.correlation.columns]
    assert len(values) == dependence.rows


def test_dependence_summary_names_what_was_dropped_and_why(dependence):
    summary = stages.dependence_summary(dependence)

    assert summary == {
        "rows": 5,
        "variables": [TEMPERATURE, DEW_POINT, PRECIPITATION, WIND_SPEED, HUMIDEX, WIND_CHILL],
        "dropped_variables": {"visibility": "all missing", "station_pressure": "constant"},
        "strong_pairs": 7,
    }


def test_dependence_reads_the_wet_hours_before_outliers_are_removed(records):
    raw, _ = records
    settings = config.WeatherDependenceConfig(
        variables=list(WeatherVariable), strong_correlation=0.4
    )

    result = stages.assess_weather_dependence(raw, settings)

    assert OUTLIER_HOUR in result.wet_hours.index
    assert result.rows == int(is_wet(raw.precipitation).sum())


# --- 04 sigma classification --------------------------------------------------------------------


def test_sigma_limits_are_the_wet_hour_mean_plus_whole_sample_deviations(records, sigma):
    _, clean = records
    wet = clean.precipitation[clean.precipitation > 0].to_numpy()
    mean, std = wet.mean(), wet.std(ddof=1)

    assert sigma.limits.limits == pytest.approx((mean + std, mean + 2 * std, mean + 3 * std))


def test_every_cleaned_hour_is_classified_by_the_limits(records, sigma):
    _, clean = records

    pd.testing.assert_series_equal(sigma.classes, sigma.limits.classify(clean.precipitation))


def test_sigma_limits_need_two_wet_hours():
    with pytest.raises(ValueError, match="at least two wet hours"):
        sigma_limits(pd.Series([0.0, 0.0, 1.5]))


def test_class_frequency_counts_every_class_in_intensity_order():
    classes = pd.Series([RainfallClass.NO_RAINFALL] * 3 + [RainfallClass.TWO_SIGMA])

    frequency = class_frequency(classes)

    assert frequency["rainfall_class"].tolist() == [str(c) for c in RainfallClass]
    assert frequency["hours"].tolist() == [3, 0, 1, 0]
    assert frequency["proportion"].tolist() == [0.75, 0.0, 0.25, 0.0]


def test_sigma_tables_hold_the_limits_the_classes_and_their_frequency(sigma):
    tables = sigma.tables()

    limits = tables["04_sigma_classification/01_sigma_limits.csv"]
    assert limits["level"].tolist() == [1, 2, 3]
    assert limits["limit_mm"].tolist() == list(sigma.limits.limits)
    classes = tables["04_sigma_classification/02_hourly_classes.csv"]
    assert list(classes.columns) == [TIME_INDEX, "rainfall_class"]
    assert classes["rainfall_class"].tolist() == sigma.classes.astype(str).tolist()


def test_sigma_summary_proportions_add_up_to_one(sigma):
    summary = sigma.summary()

    assert list(summary["proportion"]) == [str(c) for c in RainfallClass]
    assert sum(summary["proportion"].values()) == pytest.approx(1.0)
    assert sum(summary["hours"].values()) == len(sigma.classes)


# --- 05 sequence dataset ------------------------------------------------------------------------


def random_classes(count: int, seed: int = 1) -> pd.Series:
    """Classes of consecutive hours in which every class occurs throughout."""
    rng = np.random.default_rng(seed)
    classes = [list(RainfallClass)[position] for position in rng.integers(0, 4, count)]
    index = pd.date_range("2020-01-01", periods=count, freq="h", name=TIME_INDEX)
    return pd.Series(classes, index=index)


def test_each_window_is_followed_by_its_target_hour():
    classes = random_classes(60)
    codes = np.array([rainfall_class.code for rainfall_class in classes])

    result = build_sequence_dataset(classes, 5, 0.2)

    windows = np.concatenate([split.inputs for split in result.splits.values()])
    targets = np.concatenate([split.targets for split in result.splits.values()])
    times = [time for split in result.splits.values() for time in split.target_times]
    for i in range(len(targets)):
        assert windows[i].tolist() == codes[i : i + 5].tolist()
    assert targets.tolist() == codes[5:].tolist()
    assert times == classes.index[5:].tolist()


@pytest.mark.parametrize(
    ("hours", "sequence_length", "held_out_fraction"),
    [(257, 5, 0.2), (257, 7, 0.33), (100, 1, 0.5), (1000, 32, 0.2), (41, 3, 0.1)],
)
def test_splits_are_scikit_learn_chronological_splits(hours, sequence_length, held_out_fraction):
    classes = random_classes(hours)
    windows = np.arange(hours - sequence_length)
    train, held_out = train_test_split(windows, test_size=held_out_fraction, shuffle=False)
    validation, test = train_test_split(held_out, test_size=0.5, shuffle=False)
    targets = np.array([rainfall_class.code for rainfall_class in classes])[sequence_length:]

    result = build_sequence_dataset(classes, sequence_length, held_out_fraction)

    for split, positions in (
        (result.train, train),
        (result.validation, validation),
        (result.test, test),
    ):
        assert split.targets.tolist() == targets[positions].tolist()


def test_class_weights_are_scikit_learn_balanced_weights_keyed_by_code(dataset):
    codes = np.arange(len(RainfallClass))
    reference = compute_class_weight("balanced", classes=codes, y=dataset.train.targets)

    assert dataset.class_weights == dict(zip(codes.tolist(), reference.tolist(), strict=True))


def test_a_class_missing_from_the_training_targets_is_refused():
    # 196 windows of 4 hours: the first 156 train, so their targets are hours 4 to 159.
    classes = random_classes(200)
    training_hours = classes.index < classes.index[160]
    classes[training_hours & (classes == RainfallClass.THREE_SIGMA)] = RainfallClass.ONE_SIGMA

    with pytest.raises(ValueError, match=r"No training target is \['3 sigma'\]"):
        build_sequence_dataset(classes, 4, 0.2)


def test_a_record_shorter_than_one_window_is_refused():
    with pytest.raises(ValueError, match="make no window of 8 hours"):
        build_sequence_dataset(random_classes(8), 8, 0.2)


def test_windows_too_few_to_split_three_ways_are_refused():
    with pytest.raises(ValueError, match="cannot fill train, validation and test"):
        build_sequence_dataset(random_classes(10), 8, 0.2)


def test_windows_cannot_be_written(dataset):
    with pytest.raises(ValueError, match="read-only"):
        dataset.train.inputs[0, 0] = 1
    with pytest.raises(ValueError, match="read-only"):
        dataset.test.targets[0] = 1


def test_windows_need_one_target_and_time_per_window():
    with pytest.raises(ValueError, match="one target and one target time"):
        Windows(np.zeros((3, 2)), np.zeros(2), pd.date_range("2020", periods=3, freq="h"))


def test_sequence_tables_give_split_sizes_and_class_weights(dataset):
    tables = stages.sequence_tables(dataset)

    sizes = tables["05_sequence_dataset/01_split_sizes.csv"]
    assert sizes["split"].tolist() == ["train", "validation", "test"]
    assert sizes["samples"].tolist() == [
        len(dataset.train),
        len(dataset.validation),
        len(dataset.test),
    ]
    assert sizes["first_target_time"].tolist()[1] == dataset.validation.target_times[0]
    weights = tables["05_sequence_dataset/02_class_weights.csv"]
    assert weights["rainfall_class"].tolist() == [str(c) for c in RainfallClass]
    assert weights["train_samples"].sum() == len(dataset.train)
    assert weights["weight"].tolist() == [dataset.class_weights[c.code] for c in RainfallClass]


# --- 06 LSTM and 07 CNN -------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("build", "parameters"),
    [(neural_networks.build_lstm, LSTM_PARAMETERS), (neural_networks.build_cnn, CNN_PARAMETERS)],
    ids=["lstm", "cnn"],
)
def test_networks_have_the_published_size_and_one_output_per_class(build, parameters):
    model = build(PUBLISHED_SEQUENCE_LENGTH)

    assert model.count_params() == parameters
    assert model.output_shape == (None, len(RainfallClass))


@pytest.fixture(scope="module", params=["lstm", "cnn", "multivariate_lstm"])
def trained_twice(request, records, dataset):
    """The same network trained twice with the same seed."""
    _, clean = records
    train = {
        "lstm": lambda: stages.train_lstm(dataset, SMALL_NETWORK, RANDOM_STATE),
        "cnn": lambda: stages.train_cnn(dataset, SMALL_NETWORK, RANDOM_STATE),
        "multivariate_lstm": lambda: stages.train_multivariate_lstm(
            stages.prepare_multivariate_dataset(clean, dataset), SMALL_NETWORK, RANDOM_STATE
        ),
    }[request.param]
    return [train() for _ in range(2)]


def test_seeded_training_repeats_bit_for_bit(trained_twice):
    first, second = trained_twice

    np.testing.assert_array_equal(first.probabilities, second.probabilities)
    pd.testing.assert_frame_equal(first.history, second.history)


def test_training_history_has_one_row_per_epoch_with_every_metric(trained_twice):
    result, _ = trained_twice

    assert result.history["epoch"].tolist() == [1]
    assert set(result.history.columns) == {
        "epoch",
        "loss",
        "precision",
        "recall",
        "val_loss",
        "val_precision",
        "val_recall",
    }


def test_network_predictions_are_the_most_probable_class(trained_twice, dataset):
    result, _ = trained_twice

    predictions = result.tables()[f"{result.folder}/02_test_predictions.csv"]

    probabilities = predictions[list(stages.PROBABILITY_COLUMNS.values())].to_numpy()
    most_probable = [list(RainfallClass)[i] for i in probabilities.argmax(axis=1)]
    assert predictions["predicted"].tolist() == [str(c) for c in most_probable]
    assert len(predictions) == len(dataset.test)


def test_probability_columns_name_each_class_in_intensity_order():
    assert list(stages.PROBABILITY_COLUMNS.items()) == [
        (RainfallClass.NO_RAINFALL, "probability_no_rainfall"),
        (RainfallClass.ONE_SIGMA, "probability_one_sigma"),
        (RainfallClass.TWO_SIGMA, "probability_two_sigma"),
        (RainfallClass.THREE_SIGMA, "probability_three_sigma"),
    ]


def test_network_tables_are_numbered_in_their_stage_folder(trained_twice):
    result, _ = trained_twice

    assert sorted(result.tables()) == [
        f"{result.folder}/01_training_history.csv",
        f"{result.folder}/02_test_predictions.csv",
        f"{result.folder}/03_confusion_matrix.csv",
        f"{result.folder}/04_classification_report.csv",
    ]


def test_network_summary_reports_epochs_and_scores(trained_twice):
    result, _ = trained_twice

    summary = result.summary()

    assert summary["epochs"] == 1
    assert summary["accuracy"] == result.evaluation.accuracy
    assert list(summary["recall"]) == [str(c) for c in RainfallClass]


# --- 08 random forest ---------------------------------------------------------------------------


def test_forest_predictions_are_a_balanced_scikit_learn_forest_fitted_on_training_windows(dataset):
    reference = RandomForestClassifier(
        n_estimators=SMALL_FOREST.n_estimators, class_weight="balanced", random_state=RANDOM_STATE
    ).fit(dataset.train.inputs, dataset.train.targets)

    result = stages.fit_random_forest(dataset, SMALL_FOREST, RANDOM_STATE)

    expected = [
        str(RainfallClass.from_code(code)) for code in reference.predict(dataset.test.inputs)
    ]
    assert result.evaluation.predictions["predicted"].tolist() == expected


def test_forest_tables_are_numbered_like_the_network_tables(dataset):
    result = stages.fit_random_forest(dataset, SMALL_FOREST, RANDOM_STATE)

    assert sorted(result.tables()) == [
        "08_random_forest/02_test_predictions.csv",
        "08_random_forest/03_confusion_matrix.csv",
        "08_random_forest/04_classification_report.csv",
    ]


# --- 09 multivariate LSTM -----------------------------------------------------------------------


@pytest.fixture(scope="module")
def multivariate(records, dataset):
    _, clean = records
    return stages.prepare_multivariate_dataset(clean, dataset)


def training_hours(dataset) -> int:
    """The analysed hours the training windows read: up to the last training window's end."""
    return len(dataset.train) + SEQUENCE_LENGTH - 1


def covariate_positions(hourly: pd.DataFrame) -> list[int]:
    return [hourly.columns.get_loc(covariate) for covariate in COVARIATES]


def test_covariate_windows_hold_the_channels_of_the_hours_each_class_window_reads(multivariate):
    channels = covariate_channels(multivariate.hourly, multivariate.scales)

    windows = [multivariate.windows(split) for split in Split]

    assert [len(split) for split in windows] == [
        len(split) for split in multivariate.classes.splits.values()
    ]
    every_window = np.concatenate(windows)
    expected = np.stack([channels[i : i + SEQUENCE_LENGTH] for i in range(len(every_window))])
    np.testing.assert_array_equal(every_window, expected)


def test_a_covariate_window_never_reads_its_target_hour(records, dataset, multivariate):
    _, clean = records
    hourly = clean.hourly.copy()
    # The first test window's target hour; no training window reads it, so the scales stay.
    first_test_target = len(dataset.train) + len(dataset.validation) + SEQUENCE_LENGTH
    hourly.iloc[first_test_target, covariate_positions(hourly)] = OUTLYING_COVARIATES

    changed = build_multivariate_dataset(hourly, dataset)

    before, after = multivariate.windows(Split.TEST), changed.windows(Split.TEST)
    assert changed.scales == multivariate.scales
    np.testing.assert_array_equal(after[0], before[0])
    assert not np.array_equal(after[1], before[1])


def test_covariates_are_standardised_on_the_hours_the_training_windows_read(
    records, dataset, multivariate
):
    _, clean = records
    read = clean.hourly.iloc[: training_hours(dataset)]

    assert [scale.covariate for scale in multivariate.scales] == list(COVARIATES)
    for scale in multivariate.scales:
        values = read[scale.covariate].to_numpy()
        assert (scale.mean, scale.std, scale.observed_training_hours) == (
            np.nanmean(values),
            np.nanstd(values),
            np.count_nonzero(~np.isnan(values)),
        )


def test_hours_no_training_window_reads_change_neither_the_scaling_nor_the_training_windows(
    records, dataset, multivariate
):
    _, clean = records
    hourly = clean.hourly.copy()
    later, columns = slice(training_hours(dataset), None), covariate_positions(hourly)
    hourly.iloc[later, columns] = 10 * hourly.iloc[later, columns].to_numpy() + 100
    hourly.iloc[training_hours(dataset) :: 7, columns] = np.nan

    changed = build_multivariate_dataset(hourly, dataset)

    assert changed.scales == multivariate.scales
    assert changed.windows(Split.TRAIN).tobytes() == multivariate.windows(Split.TRAIN).tobytes()
    assert not np.array_equal(changed.windows(Split.TEST), multivariate.windows(Split.TEST))


def test_the_last_hour_a_training_window_reads_shapes_the_scaling(records, dataset, multivariate):
    _, clean = records
    hourly = clean.hourly.copy()
    hourly.iloc[training_hours(dataset) - 1, covariate_positions(hourly)] = OUTLYING_COVARIATES

    changed = build_multivariate_dataset(hourly, dataset)

    for new, old in zip(changed.scales, multivariate.scales, strict=True):
        assert new.mean != old.mean


def test_a_missing_covariate_is_the_training_mean_and_flagged():
    nan = np.nan
    hourly = pd.DataFrame(
        {TEMPERATURE: [1.0, nan], HUMIDITY: [nan, 50.0], PRESSURE: [100.0, 101.0]}
    )
    scales = (
        CovariateScale(TEMPERATURE, mean=2.0, std=4.0, observed_training_hours=10),
        CovariateScale(HUMIDITY, mean=70.0, std=10.0, observed_training_hours=10),
        CovariateScale(PRESSURE, mean=100.5, std=0.5, observed_training_hours=10),
    )

    channels = covariate_channels(hourly, scales)

    # Standardised temperature, humidity and pressure, then their missing flags.
    assert channels.tolist() == [
        [-0.25, 0.0, -1.0, 0.0, 1.0, 0.0],
        [0.0, -2.0, 1.0, 1.0, 0.0, 0.0],
    ]
    assert channels.dtype == np.float32


@pytest.mark.parametrize(
    ("value", "observed"),
    [(np.nan, "0"), (100.0, r"\d+"), (101.3, r"\d+")],
    # 101.3 has an inexact floating-point mean, so its standard deviation is about 1e-14, not 0.
    ids=["never observed", "constant", "constant with an inexact mean"],
)
def test_a_covariate_never_observed_or_constant_in_the_training_hours_is_refused(
    records, dataset, value, observed
):
    _, clean = records
    hourly = clean.hourly.copy()
    hourly.iloc[: training_hours(dataset), hourly.columns.get_loc(PRESSURE)] = value

    with pytest.raises(
        ValueError,
        match=rf"^station_pressure has fewer than two distinct values in the {observed} hours "
        r"of the training windows that observe it; it cannot be standardised\.$",
    ):
        build_multivariate_dataset(hourly, dataset)


def test_a_scale_that_cannot_standardise_is_refused():
    with pytest.raises(
        ValueError,
        match=r"^station_pressure was observed in 10 hours of the training windows with "
        r"standard deviation 0\.0; it cannot be standardised\.$",
    ):
        CovariateScale(PRESSURE, mean=100.0, std=0.0, observed_training_hours=10)


@pytest.mark.parametrize(
    "mismatch",
    [
        lambda hourly: hourly.drop(hourly.index[len(hourly) // 2]),
        # The targets' hours still match; only the first window's hours run backwards.
        lambda hourly: hourly.iloc[
            [*reversed(range(SEQUENCE_LENGTH)), *range(SEQUENCE_LENGTH, len(hourly))]
        ],
    ],
    ids=["an hour missing", "the first hours out of time order"],
)
def test_hours_other_than_those_the_class_windows_were_cut_from_are_refused(
    records, dataset, mismatch
):
    _, clean = records

    with pytest.raises(ValueError, match="The hours are not the ones the class windows were cut"):
        build_multivariate_dataset(mismatch(clean.hourly), dataset)


def test_covariate_windows_are_read_only_float32(dataset, multivariate):
    windows = multivariate.windows(Split.TRAIN)

    assert windows.dtype == np.float32
    assert windows.shape == (len(dataset.train), SEQUENCE_LENGTH, COVARIATE_CHANNELS)
    with pytest.raises(ValueError, match="read-only"):
        windows[0, 0, 0] = 1.0


def published_layer_configs(model: keras.Model) -> list[dict]:
    """The settings of each layer of a kind the published LSTM has, in order, names excluded."""
    kinds = (keras.layers.Embedding, keras.layers.LSTM, keras.layers.Dropout, keras.layers.Dense)
    return [
        {key: value for key, value in layer.get_config().items() if key != "name"}
        for layer in model.layers
        if isinstance(layer, kinds)
    ]


def test_multivariate_lstm_is_the_published_lstm_with_the_covariates_beside_each_code():
    model = neural_networks.build_multivariate_lstm(PUBLISHED_SEQUENCE_LENGTH)
    published = neural_networks.build_lstm(PUBLISHED_SEQUENCE_LENGTH)

    assert model.count_params() == MULTIVARIATE_LSTM_PARAMETERS
    assert model.output_shape == (None, len(RainfallClass))
    assert [tensor.name for tensor in model.inputs] == ["class_codes", "covariates"]
    first_lstm = next(layer for layer in model.layers if isinstance(layer, keras.layers.LSTM))
    # The embedded code and six covariate channels, into the four gates of 50 units.
    assert tuple(first_lstm.cell.kernel.shape) == (7, 200)
    assert published_layer_configs(model) == published_layer_configs(published)


def test_the_multivariate_lstm_is_scored_on_the_lstm_test_windows(dataset, multivariate):
    lstm = stages.train_lstm(dataset, SMALL_NETWORK, RANDOM_STATE)

    result = stages.train_multivariate_lstm(multivariate, SMALL_NETWORK, RANDOM_STATE)

    columns = [TIME_INDEX, "actual"]
    pd.testing.assert_frame_equal(
        result.tables()["09_multivariate_lstm/02_test_predictions.csv"][columns],
        lstm.tables()["06_lstm/02_test_predictions.csv"][columns],
    )


def test_multivariate_dataset_tables_give_the_scaling_imputation_and_hours(records, multivariate):
    _, clean = records

    tables = stages.multivariate_dataset_tables(multivariate)

    scaling = tables["09_multivariate_lstm/05_covariate_scaling.csv"]
    assert list(scaling.columns) == ["covariate", "mean", "std", "observed_training_hours"]
    assert scaling["covariate"].tolist() == list(COVARIATES)
    imputed = tables["09_multivariate_lstm/06_imputed_covariates.csv"]
    assert list(imputed.columns) == ["split", "covariate", "windows", "windows_with_imputed_hours"]
    assert len(imputed) == len(Split) * len(COVARIATES)
    hourly = tables["09_multivariate_lstm/07_hourly_covariates.csv"]
    assert list(hourly.columns) == [TIME_INDEX, *COVARIATES]
    assert len(hourly) == len(clean.hourly)


def test_imputed_windows_are_the_windows_that_read_a_missing_hour(records, dataset, multivariate):
    _, clean = records
    expected, start = [], 0
    for split, windows in dataset.splits.items():
        for covariate in COVARIATES:
            missing = clean.hourly[covariate].isna().to_numpy()
            reads_missing = [
                missing[i : i + SEQUENCE_LENGTH].any() for i in range(start, start + len(windows))
            ]
            expected.append((str(split), str(covariate), len(windows), sum(reads_missing)))
        start += len(windows)

    table = stages.multivariate_dataset_tables(multivariate)[
        "09_multivariate_lstm/06_imputed_covariates.csv"
    ]

    assert list(table.itertuples(index=False, name=None)) == expected
    assert table["windows_with_imputed_hours"].sum() > 0  # the synthetic record has gaps


# --- evaluation ---------------------------------------------------------------------------------


def make_windows(targets: list[int]) -> Windows:
    """Test windows with these target codes; evaluation reads only the targets and times."""
    count = len(targets)
    return Windows(
        np.zeros((count, 2)), np.array(targets), pd.date_range("2020", periods=count, freq="h")
    )


# Codes: 0 = 1 sigma, 1 = 2 sigma, 2 = 3 sigma, 3 = No-Rainfall. 3 sigma is never predicted.
ACTUAL = [3, 3, 3, 3, 3, 3, 0, 0, 0, 1, 1, 2, 2, 3, 0]
PREDICTED = [3, 3, 3, 0, 3, 3, 0, 1, 0, 1, 0, 1, 3, 3, 3]
NAMES_IN_CODE_ORDER = ["1 sigma", "2 sigma", "3 sigma", "No-Rainfall"]


@pytest.fixture(scope="module")
def evaluation():
    return evaluate(np.array(PREDICTED), make_windows(ACTUAL))


def test_report_equals_scikit_learn_in_intensity_order(evaluation):
    reference = classification_report(
        ACTUAL, PREDICTED, target_names=NAMES_IN_CODE_ORDER, output_dict=True, zero_division=0
    )

    report = evaluation.report.set_index("rainfall_class")

    assert report.index.tolist() == [*(str(c) for c in RainfallClass), "macro avg", "weighted avg"]
    for row in report.index:
        assert report.loc[row, "precision"] == reference[row]["precision"]
        assert report.loc[row, "recall"] == reference[row]["recall"]
        assert report.loc[row, "f1_score"] == reference[row]["f1-score"]
        assert report.loc[row, "support"] == reference[row]["support"]


def test_confusion_matrix_equals_scikit_learn_in_intensity_order(evaluation):
    codes = [c.code for c in RainfallClass]
    reference = confusion_matrix(ACTUAL, PREDICTED, labels=codes)

    matrix = evaluation.confusion_matrix

    assert matrix["actual"].tolist() == [str(c) for c in RainfallClass]
    np.testing.assert_array_equal(matrix[[str(c) for c in RainfallClass]].to_numpy(), reference)


def test_accuracy_and_macro_f1_are_the_report_scores(evaluation):
    reference = classification_report(ACTUAL, PREDICTED, output_dict=True, zero_division=0)

    assert evaluation.accuracy == reference["accuracy"]
    assert evaluation.macro_f1 == reference["macro avg"]["f1-score"]


def test_predictions_name_the_actual_and_predicted_classes(evaluation):
    predictions = evaluation.predictions

    assert list(predictions.columns) == [TIME_INDEX, "actual", "predicted"]
    assert predictions["actual"].tolist()[:1] == ["No-Rainfall"]
    assert predictions["predicted"].tolist()[3] == "1 sigma"


def test_one_prediction_per_test_window_is_required():
    with pytest.raises(ValueError, match="exactly one predicted code per test window"):
        evaluate(np.array([3, 3]), make_windows([3, 3, 3]))
