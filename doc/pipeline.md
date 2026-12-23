# Pipeline map

This page covers the whole run: which module owns what, what each stage writes, where the
data come from, and which configuration keys steer each step. `src/workflow.py` holds the run
lifecycle (`main`) and the visible sequence of stages (`run_study`). Function-level details
live in the docstrings; the formulas are in
[theoretical_background.md](theoretical_background.md).

## Modules

Helpers have one grouping level. `definitions` holds the validated inputs and the shared
scientific types; `analysis` holds the statistics and the models. The stages and run support
sit directly under `helpers`. Imports name the module that owns the code; there are no
re-export layers.

| File | Owns |
|---|---|
| `src/workflow.py` | Run setup and teardown, the stage sequence, the decision to train each classifier, saving tables and models as stages finish |
| `src/preprocessing.py` | The only store reader (`load_record`): the station's timezone and standard offset, the hourly values of both observation datasets, their agreement check; and the cleaning (`clean_record`) |
| `src/postprocessing.py` | Writing stage tables, the two model formats (`save_network`, `save_random_forest`), experiment parameters, the run summary and run metadata |
| `src/helpers/stages.py` | The scientific stages and their result records: the tables each stage saves and its summary values |
| `src/helpers/run_support.py` | Run folders and the names of their records, run logging, startup provenance, finding completed runs and reading their tables and summary |
| `src/helpers/definitions/config.py` | The YAML schema (strict, frozen Pydantic models), `load`, `from_mapping`, `Settings.snapshot`, the loaded file's path |
| `src/helpers/definitions/value_domain.py` | `RainfallClass` and its model codes, `WeatherVariable`, `RecordSeries`, `SigmaLimits` (the class rule), `StoreSnapshot`, `RecordSources`, `RawRecord`, `CleanRecord` |
| `src/helpers/analysis/record_statistics.py` | `stationarity` (augmented Dickey-Fuller) and `describe` |
| `src/helpers/analysis/weather_dependence.py` | `spearman_dependence`: screening, pairwise Spearman correlations, overlaps, strong pairs |
| `src/helpers/analysis/sigma_classification.py` | `sigma_limits` from the wet hours, `class_frequency` |
| `src/helpers/analysis/sequence_dataset.py` | Windows of class codes, the chronological split, balanced class weights |
| `src/helpers/analysis/weather_covariates.py` | The multivariate LSTM's inputs: `COVARIATES`, their scaling on the hours the training windows read (`CovariateScale`), the missing-value flags (`covariate_channels`), `MultivariateDataset` and `build_multivariate_dataset` |
| `src/helpers/analysis/neural_networks.py` | Seeding and op determinism, `build_lstm`, `build_cnn`, `build_multivariate_lstm`, `train_network`, `train_multivariate_network`, `predict_probabilities`, `predict_multivariate_probabilities` |
| `src/helpers/analysis/random_forest.py` | `train_random_forest` |
| `src/helpers/analysis/evaluation.py` | `evaluate`: test predictions, confusion matrix, classification report, accuracy, macro F1 |
| `scripts/verify_paper.py` | The published numbers, checked against a completed run |
| `scripts/paper_figures.py` | The six data figures of the paper, redrawn from a completed run |

Import direction:
- `definitions`: `value_domain` imports nothing internal, and `config` imports only
  `value_domain`.
- `analysis` modules import `definitions`; those that read the windows also import
  `sequence_dataset`. `weather_covariates` imports `sequence_dataset` and `value_domain`, and
  `neural_networks` imports `weather_covariates` for the multivariate LSTM's inputs.
- `stages` imports `analysis` and `definitions`.
- `preprocessing` imports `definitions` and `research_store`.
- The workflow imports everything.
- The paper scripts import only `run_support` and `value_domain`, so they never load
  TensorFlow. The notebook imports those two and `paper_figures`, for the paper's
  prediction window.

## Domain model

- **Rainfall classes.** `RainfallClass` lists the four classes in intensity order:
  No-Rainfall, 1 sigma, 2 sigma, 3 sigma.
  - `code` is the integer a model reads and predicts. `CLASS_CODES` keeps the original
    LabelEncoder's alphabetical order: 1 sigma = 0, 2 sigma = 1, 3 sigma = 2, No-Rainfall = 3.
    The CNN and the forest read codes as numbers, so this order is part of the published
    models.
- **Weather variables.** `WeatherVariable` names the ten variables in snake_case. The store's
  names are translated to them in `preprocessing.STORE_VARIABLES` and nowhere else.
- **Weather covariates.** `weather_covariates.COVARIATES` names the three variables the
  multivariate LSTM reads: temperature, relative humidity, station pressure. It is a constant,
  like the architecture sizes, because it defines the model.
  - `CovariateScale(covariate, mean, std, observed_training_hours)` checks that the mean and
    the standard deviation are finite and that the standard deviation is positive.
  - `MultivariateDataset(classes, hourly)` holds the stage-05 `SequenceDataset` itself and
    the covariates of the hours its windows were cut from. It checks once that the columns
    follow `COVARIATES`, that the hours run in time order and that the hours after the first
    L are the class windows' targets (the classes keep no time of the first L). It then
    derives `scales` from the hours the training windows read, refusing a covariate with
    fewer than two distinct observed values there. `windows(split)` derives a split's
    covariate windows on demand, read-only, so the hourly covariates stay their only copy;
    `windows_with_imputed_hours(split)` counts, per covariate, the windows that read a
    missing value.
- **Sigma limits.** `SigmaLimits(wet_mean, wet_std)` checks that both values are finite and
  that the standard deviation is positive.
  - `limits` returns mean + k × std for k = 1..`SIGMA_LEVELS` (3).
  - `classify` is the class rule, written once.
- **Records.**
  - `RawRecord(hourly, sources)` holds every hour of the period, before cleaning. It has one
    row per consecutive hour, indexed by naive local standard time (`time`), with NaN where
    a variable was not observed.
  - `CleanRecord(hourly, removed_outliers, outlier_bound_mm)` holds the analysed hours. The
    two frames share no hour, precipitation is present in every analysed hour, and the
    outliers are exactly the hours above the bound.
  - Both check their index, columns and values once, when built. Their value arrays are
    read-only:
    - element writes and in-place value changes raise;
    - replacing a whole column, `update`, and reshaping in place do not raise.

    So stages must not modify them.
- **Provenance.** `RecordSources` names the three `StoreSnapshot`s read (dataset and snapshot
  ID), the station's IANA timezone and its standard UTC offset.
- **Result records beside their producers.** `DescriptiveStatistics`, `StationarityTest`,
  `WeatherDependence` (with `ScreeningReason`), `Windows` and `SequenceDataset` (with
  `Split`), and `ClassifierEvaluation`. The window arrays are read-only, because every
  classifier reads the same windows.
- **Stage records.** `RecordStatistics`, `SigmaClassification`, `NetworkResult` and
  `ForestResult` hold computed results only. `NetworkResult.folder` names each network's
  folder (`LSTM_FOLDER`, `CNN_FOLDER`, `MULTIVARIATE_LSTM_FOLDER`); the forest's is always
  `FOREST_FOLDER`. `tables()` returns `{path in the run folder: DataFrame}` and `summary()`
  returns the outcome scalars. The records defined in other modules (the input record, the
  weather dependence, the sequence dataset and the multivariate dataset) get table functions,
  and summary functions where they report one, in `stages.py` instead.

## Stages

`main` loads and cleans the record before the run folder exists. `run_study(settings, raw,
clean, save_dir)` then calls the stages below in order:
- After each stage it adds the record's tables to the run outputs.
- A trained model is saved as soon as its stage finishes.
- If a stage raises, the tables of the stages that finished are saved and the original error
  is re-raised.

No stage writes a file. The network stages do change process-wide state: they turn on
TensorFlow's op determinism and reseed Python, NumPy and TensorFlow before building their
network.

```mermaid
flowchart TD
    store[(Research data store)] --> load[load_record: every hour of the period]
    load --> clean[clean_record: observed hours, outliers removed]
    load --> dependence[03 Spearman dependence on the wet hours]
    load --> statistics[02 stationarity and descriptive statistics]
    clean --> statistics
    clean --> sigma[04 sigma limits and hourly classes]
    sigma --> sequences[05 windows, split, class weights]
    sequences --> lstm[06 LSTM]
    sequences --> cnn[07 CNN]
    sequences --> forest[08 random forest]
    clean --> mvlstm[09 multivariate LSTM]
    sequences --> mvlstm
```

**01 input record.** `preprocessing.load_record` and `clean_record` run before the run
folder exists (see [Inputs from the store](#inputs-from-the-store)). Cleaning:
1. Hours whose precipitation is missing are dropped.
2. The bound Q3 + multiplier × IQR is computed from the wet hours.
3. Hours above the bound are removed.

With the shipped settings: 98,504 period hours, of which 87,617 are observed and 10,887
missing; a bound of 33.2 mm; 2 outliers removed; 87,615 analysed hours, 7,130 of them wet.

Writes:
- `01_hourly_precipitation.csv` (time, precipitation_mm): the analysed hours;
- `02_removed_outliers.csv` (time, precipitation_mm), header only when none are removed;
- `03_missing_hours.csv` (time): the period's hours without precipitation.

Summary: `raw_hours`, `missing_precipitation_hours`, `observed_hours`, `wet_hours`,
`outlier_bound_mm`, `removed_outliers`, `cleaned_hours`, `cleaned_wet_hours`,
`first_observed_hour`, `last_observed_hour`.

Config: `data`, `preprocessing.outlier_iqr_multiplier`.

**02 record statistics.** `describe_record` runs augmented Dickey-Fuller tests on two series,
each in row order: the analysed hours (`cleaned`) and their wet hours (`cleaned_wet_hours`).
It also describes four precipitation series: `raw` (every observed hour), `raw_wet_hours`,
`cleaned` and `cleaned_wet_hours`.

Writes:
- `01_stationarity.csv` (series, statistic, p_value, used_lags, n_observations,
  critical_1pct, critical_5pct, critical_10pct);
- `02_descriptive_statistics.csv` (series, count, mean, std, min, q25, median, q75, max).

Summary: `stationarity_p_value.{cleaned, cleaned_wet_hours}` and
`descriptive_statistics.<series>.<statistic>`, every statistic of the four series. An
undefined statistic is saved as null.

Config: none.

**03 weather dependence.** `assess_weather_dependence` correlates the configured variables
over the wet hours of the record as loaded, before outlier removal: 7,132 hours with the
shipped settings.
1. A variable that is missing or constant in every such hour is dropped. Visibility is
   never reported at this automatic station.
2. Hours missing every remaining variable are dropped.
3. Each pair is correlated on the hours where both are observed.

A pair with no hour in common (humidex × wind chill) has an undefined correlation, saved as
an empty cell.

Writes:
- `01_spearman_correlation.csv` and `02_pair_counts.csv`: a `variable` column, then one
  column per kept variable, in configuration order;
- `03_strong_pairs.csv` (first, second, rho, overlapping_hours): each unordered pair with
  |rho| above the threshold, once, in matrix order;
- `04_wet_hour_variables.csv` (time, then the kept variables): the values correlated.

Summary: `rows`, `variables`, `dropped_variables` (variable: reason), `strong_pairs`.

Config: `analysis.weather_dependence.variables`, `strong_correlation`.

**04 sigma classification.** `classify_hours` computes the limits from the mean and sample
standard deviation of the analysed wet hours, then classifies every analysed hour through
`SigmaLimits.classify`.

Writes:
- `01_sigma_limits.csv` (level, limit_mm): all three limits, although the third bounds no
  class;
- `02_hourly_classes.csv` (time, rainfall_class): join it with `01_input_record` on `time`
  for the precipitation;
- `03_class_frequency.csv` (rainfall_class, hours, proportion), in intensity order.

Summary: `wet_mean_mm`, `wet_std_mm`, `limits_mm`, `hours.<class>`, `proportion.<class>`.

Config: none. `SIGMA_LEVELS` is a constant.

**05 sequence dataset.** `prepare_sequences` builds `sequence_length`-hour windows of class
codes, each with the code of the next analysed hour as its target. It splits them in time
order into train, validation and test. It computes balanced class weights from the training
targets, and raises if a class never occurs there. With the shipped settings the splits are
70,066 / 8,758 / 8,759 windows, and the test targets run from 2024-03-06 15:00 to
2025-03-06 23:00.

Writes:
- `01_split_sizes.csv` (split, samples, first_target_time, last_target_time);
- `02_class_weights.csv` (rainfall_class, code, train_samples, weight).

Summary: `samples.{train, validation, test}`.

Config: `analysis.forecasting.sequence_length`, `held_out_fraction`.

**06 LSTM and 07 CNN.** Each runs only when its `enabled` flag is true, a decision made in
`run_study`. `train_lstm` and `train_cnn` work the same way:
1. Seed and make TensorFlow deterministic.
2. Build the network.
3. Fit it with the class weights, validating every epoch.
4. Predict the test windows and score the argmax.

Writes:
- `01_training_history.csv` (epoch, 1-based, then every Keras metric: loss, precision,
  recall, val_loss, val_precision, val_recall);
- `02_test_predictions.csv` (time, actual, predicted, probability_no_rainfall,
  probability_one_sigma, probability_two_sigma, probability_three_sigma; the names are
  `stages.PROBABILITY_COLUMNS`);
- `03_confusion_matrix.csv` (actual, then one column per predicted class);
- `04_classification_report.csv` (rainfall_class, precision, recall, f1_score, support): the
  four classes in intensity order, then `macro avg` and `weighted avg`;
- `model.keras` (architecture, weights, optimizer state), written by
  `postprocessing.save_network`.

Summary: `epochs`, `accuracy`, `macro_f1`, `recall.<class>`.

Config: `analysis.forecasting.lstm` / `cnn` (`enabled`, `epochs`, `batch_size`),
`random_state`.

**08 random forest.** Runs only when enabled. `fit_random_forest` fits a class-balanced
forest on the training windows (the validation windows are unused, as in the original) and
scores its predictions on the test windows.

Writes:
- `02_test_predictions.csv` (time, actual, predicted);
- `03_confusion_matrix.csv` and `04_classification_report.csv`, numbered like the network
  folders so a file name means the same in every model folder;
- `model.joblib`, written by `postprocessing.save_random_forest`.

Summary: `accuracy`, `macro_f1`, `recall.<class>`.

Config: `analysis.forecasting.random_forest` (`enabled`, `n_estimators`), `random_state`.

**09 multivariate LSTM** (this repository's extension, not in the paper). Runs only when
enabled, after every other stage, and reads only records stages 01–08 have finished with: the
analysed hours (`clean`) and the stage-05 dataset itself.
1. `prepare_multivariate_dataset` takes temperature, relative humidity and station pressure
   of every analysed hour and standardises each on the hours the training windows read, the
   first `n_train + L − 1` (`weather_covariates.training_window_hours`; 70,097 with the
   shipped settings). A missing value becomes the training mean, 0 after standardising, and a
   flag channel marks it. It raises when a covariate has fewer than two distinct observed
   values in those hours (never observed, or constant), when the hours run out of time
   order, or when the hours after the first L are not the class windows' targets.
2. `train_multivariate_lstm` seeds, builds `build_multivariate_lstm`, fits it as stage 06
   fits the LSTM, with the same class weights and the LSTM's `epochs` and `batch_size`, then
   predicts the test windows and scores the argmax.

The network reads two named inputs per window: `class_codes`, the stage-05 windows unchanged,
and `covariates`, (windows, L, 6) float32: the three standardised values, then the three
flags, of the hours whose codes the window reads. Its test windows are stage 06's, so the
`time` and `actual` columns of `02_test_predictions.csv` equal 06's row for row. The formulas
are in [theoretical_background.md](theoretical_background.md) (Sections 7 and 9).

Writes `01_training_history.csv` to `04_classification_report.csv` with the names and columns
of stage 06, `model.keras`, and:
- `05_covariate_scaling.csv` (covariate, mean, std, observed_training_hours): one row per
  covariate, in `COVARIATES` order; the standard deviation is the population one (ddof 0);
- `06_imputed_covariates.csv` (split, covariate, windows, windows_with_imputed_hours): nine
  rows, the windows of each split that read a filled value of each covariate. With the
  shipped settings: training 922 / 4,984 / 83 of 70,066, validation and test none;
- `07_hourly_covariates.csv` (time, temperature, relative_humidity, station_pressure): the
  covariates of every analysed hour in their units, missing as an empty cell. With
  `04_sigma_classification/02_hourly_classes.csv` and the saved settings it rebuilds the
  saved model's inputs exactly.

Tables 05–07 are added to the outputs before training, so a failure in training still saves
them; tables 01–04, the model and the run summary are then not written, as for any failed
stage.

Summary: `epochs`, `accuracy`, `macro_f1`, `recall.<class>`, as for stage 06.

Config: `analysis.forecasting.multivariate_lstm.enabled`, and `analysis.forecasting.lstm`'s
`epochs` and `batch_size`, which stage 09 reads even when the LSTM itself is disabled;
`random_state`.

Log: "Standardising temperature, relative_humidity, station_pressure on the 70097 hours the
training windows read", "Training the multivariate LSTM: 200 epochs, batch size 25", one
line per epoch, "09_multivariate_lstm test accuracy …" and "Saved model.keras to
09_multivariate_lstm".

A disabled classifier has no folder, and its summary entry is null.

## Results layout

```text
data/results/Extreme rainfall forecasting -- <YYYYmmdd_HHMMSS> -- <4 hex>/
  00_run_logs.log
  00_experiment_parameters.yaml    # every validated setting, written before any calculation
  00_run_summary.yaml              # outcome scalars of every stage
  00_run_metadata.yaml             # provenance, store snapshots and the final status
  01_input_record/ ... 09_multivariate_lstm/   # numbered CSV tables per stage, and the models
  <stage>/figures/                 # written later by notebooks/analysis.ipynb
```

- **Tables.** CSV without an index. NaN becomes an empty cell and an infinite value is
  refused. A table without rows is written as its header, so the files a stage leaves never
  depend on the data. Read floats back with `float_precision="round_trip"` for exact values:
  pandas' default parser can differ in the last digit.
- **Summary.** `00_run_summary.yaml` holds outcomes only, under the keys `input_record`,
  `record_statistics`, `weather_dependence`, `sigma_classification`, `sequence_dataset`,
  `lstm`, `cnn`, `random_forest` and `multivariate_lstm`.
- **Metadata.** `00_run_metadata.yaml` is collected before any calculation. It records:
  - the experiment ID, start time and configuration path;
  - the Git commit and dirty state of this repository, and of the repository the
    research store is installed from (`research_store_commit`, `research_store_git_dirty`;
    `unknown` and null when it has no repository of its own);
  - the SHA-256 of every `.py` file under `src/` and `scripts/`;
  - the versions of tensorflow, keras, numpy, pandas, scikit-learn, scipy, statsmodels and
    research-data-store;
  - the Python version, platform, user, host, working directory and command;
  - `data_sources`: for each of `observations`, `precipitation` and `climate_stations`, the
    `dataset_name` and `snapshot_id`, plus `timezone_name` and `utc_offset_hours`.
- **Final status.** At teardown the metadata gains the status (`completed`, `failed` or
  `interrupted`), the end time and the duration in minutes. A failed run adds `error_type`
  and `error_message`.
- **Early failures.** A failure while collecting provenance still leaves a minimal record,
  and a failure while saving metadata never hides the error that stopped the run.
- **Readers.** Readers of saved runs accept only completed runs:
  `run_support.completed_run_settings` and `latest_completed_run`. Missing, truncated or
  status-less metadata counts as not completed. `completed_run_settings` also re-validates
  the saved `00_experiment_parameters.yaml` against the current schema, so it refuses a run
  saved before stage 09 existed ("analysis.forecasting.multivariate_lstm Field required");
  `latest_completed_run` does not read the settings and can still return such a run. It
  orders runs by the timestamp in their names, and runs named in the same second by the start
  time their metadata records. `run_support.read_table` and `read_summary` read a run's
  tables (floats round-tripped) and summary for the scripts and the notebook; the record file
  names are constants there (`RUN_LOG_FILE`, `EXPERIMENT_PARAMETERS_FILE`,
  `RUN_SUMMARY_FILE`, `RUN_METADATA_FILE`).
- **Writers.** A summary or metadata value that cannot be saved (NaN, inf) is rejected before
  the file is opened, and each record is written beside its final name and moved into place in
  one step, so no truncated record is left behind.

## Inputs from the store

`preprocessing.load_record(settings.data)` is the only code that reads the research data
store (`research_store.load` and `research_store.describe`, from the sibling database
repository). It reads three datasets for the configured Climate ID, in this order. Their
names are module constants, not settings: the loader is written for exactly these datasets
(their variable names and units, their clocks and HLY01's resolution), so naming another
could not change the result.

| Constant | Dataset | Variables read |
|---|---|---|
| `STATIONS_DATASET` | `eccc_station_inventory` | `timezone_name`; exactly one row is required |
| `OBSERVATIONS_DATASET` | `eccc_climate_hourly_observations` | all ten `WeatherVariable`s; its precipitation is used only for the agreement check |
| `PRECIPITATION_DATASET` | `eccc_hly01_observations` | `precipitation_amount_1h` |

**Units.** Each variable must be stored in the unit the study reads
(`preprocessing.STORE_VARIABLES`). Loading converts nothing, so a variable in another unit
is refused.

| Variable | Store name | Unit |
|---|---|---|
| temperature | air_temperature | degC |
| dew_point_temperature | dew_point_temperature | degC |
| relative_humidity | relative_humidity | % |
| precipitation | precipitation_amount_1h | mm |
| wind_direction | wind_direction | degree_true (calm: missing) |
| wind_speed | wind_speed | km/h |
| visibility | visibility | km |
| station_pressure | station_pressure | kPa |
| humidex | humidex | 1 |
| wind_chill | wind_chill | 1 |

**Clock.** The store keeps UTC intervals; the study labels each hour in ECCC's local
standard time (LST), with no daylight saving.
- **Standard offset.** It comes from the station's IANA timezone: `utcoffset − dst`, checked
  on every day the period's hours touch, from the day the first hour begins (one hour
  before `start`) to the day the last one ends (one hour before `end`). America/Toronto
  gives UTC − 5 h. An unknown zone, a daylight shift larger than one hour, or a period that
  crosses a change of standard offset is refused rather than guessed.
- **Hour label.** An hour's label is the end of its interval, in LST, minus the dataset's
  delay: `label = time_end (UTC) + offset − delay`. The store selects intervals by their
  start, so the hours labelled [start, end) are requested as the UTC starts
  [start − 1 h + delay − offset, end − 1 h + delay − offset). Only one-hour intervals are
  read; HLY01 also holds 5- and 15-minute rows. The delays are two constants:
  - `OBSERVATIONS_DELAY` = 0: a climate-hourly row is the hour ending at its label.
  - `PRECIPITATION_DELAY` = 1 h: the store files each HLY01 total one hour late, a defect its
    registry documents, so HLY01's `time_start` is ECCC's label. When the store corrects it,
    set this constant to zero; until then the agreement check refuses the record rather than
    shift every total by an hour.
- **Rounding.** HLY01 stores tenths of a millimetre times 0.1, so some amounts come back one
  binary digit away from the published decimal. HLY01's precipitation is rounded to ECCC's
  0.1 mm (`PRECIPITATION_DECIMALS`) before it is compared or used. Climate-hourly's is
  compared as stored; it is already on that grid.

**Record.** Both datasets are reindexed onto every hour of the period, with NaN where a
dataset has no value. Precipitation comes from HLY01 and every other variable from
climate-hourly.

**Agreement check.** The two datasets' precipitation must be equal in every hour both
observed; otherwise loading stops with "report different precipitation in N of the M hours
both observed". In those hours it catches a clock that no longer matches its delay constant
and a value one dataset revised to another value. It compares nothing else, so these pass
it and change the record:
- a value revised to missing in either dataset (as ECCC did to 289 hours of July 2022 in
  climate-hourly);
- an hour only one dataset holds: a total only HLY01 holds is used unchecked, and an hour
  only climate-hourly holds has no precipitation in the record;
- the same revision made in both datasets.

Only `scripts/verify_paper.py` notices those, as a change in a published number. The
climate-hourly service no longer returns 310 of the published record's observed hours, so it
cannot replace HLY01; see [migration.md](migration.md).

**Refusals.** Loading raises before any run folder exists when:
- there is no store at `store_path` (`FileNotFoundError`);
- the installed research store does not declare one of the three datasets or one of its
  variables (`KeyError`): the database checkout is of the wrong revision, see the README's
  installation section;
- the store holds nothing of a dataset for the station and period (`ValueError`): the
  dataset has no committed snapshot (not ingested) or no fragment covers the period. The
  store raises `LookupError`; loading turns it into a message that names the store and the
  dataset and points to `paper/REPRODUCE.md` for the ingest. For the two observation
  datasets it also names the station and the period (LST) and points to `data.period`;
- the inventory does not have exactly one row for the station, or that row has no timezone;
- the standard offset cannot be determined, or changes during the period;
- a variable is stored in another unit;
- a dataset has no observed value in the period;
- a dataset repeats an hour or returns one off the period's hours;
- the precipitation of the two datasets differs in an hour both observed.

**Snapshots.** Each dataset's snapshot ID is recorded in the run metadata and logged. A run
reads the store's latest snapshot of each dataset; nothing pins one, so a rerun after a new
ingest reads the new data, and only the metadata shows it.

**Period.** The shipped period is [2013-12-10 16:00, 2025-03-07 00:00) LST, the first and
last hours the published study observed (98,504 hours). The store holds HLY01 precipitation
from 2004-04-19, so a longer period is possible, but it no longer reproduces the paper.

## Configuration

`data/inputs/config/config.yaml` is the only run file. Every field is required. Relative
paths are relative to the working directory, so run from the repository root.

| YAML key | Used by |
|---|---|
| `data.store_path` | `load_record`: the research data store (`../database/ResearchDataStore`) |
| `data.climate_id` | `load_record`: the station, as a quoted string of digits and capital letters |
| `data.period.start`, `end` | `load_record`: `"YYYY-MM-DD HH:MM"` LST, quoted; start inclusive, end exclusive |
| `preprocessing.outlier_iqr_multiplier` | `clean_record` (01): the multiplier of the IQR above Q3 |
| `analysis.weather_dependence.variables` | Stage 03: the variables and the matrix order |
| `analysis.weather_dependence.strong_correlation` | Stage 03: the \|rho\| threshold of a strong pair |
| `analysis.forecasting.sequence_length` | Stage 05: hours per window |
| `analysis.forecasting.held_out_fraction` | Stage 05: the share of windows held out, halved into validation and test |
| `analysis.forecasting.random_state` | Stages 06–09: the network seed and the forest's `random_state` |
| `analysis.forecasting.lstm` | Stage 06: `enabled`, `epochs`, `batch_size`. Stage 09 also trains with its `epochs` and `batch_size`, whether or not `enabled` is true |
| `analysis.forecasting.cnn` | Stage 07: `enabled`, `epochs`, `batch_size` |
| `analysis.forecasting.random_forest` | Stage 08: `enabled`, `n_estimators` |
| `analysis.forecasting.multivariate_lstm` | Stage 09: `enabled` only; it trains with `lstm`'s epochs and batch size |
| `postprocessing.save_path` | Results root |

Validation happens once, when the file is loaded. It rejects:
- repeated keys, which YAML would otherwise resolve silently by keeping the last one;
- unknown keys, and missing ones. The removed `data.sources` (the datasets are constants
  now, see [Inputs from the store](#inputs-from-the-store)) and `data.raw_data_dir` are
  unknown keys, and so is `multivariate_lstm.epochs` or `batch_size`: stage 09 has no
  training settings of its own;
- YAML booleans in numeric fields, floats in integer fields, and anything but a boolean in
  `enabled`;
- NaN and infinity;
- `store_path` or `save_path` given as an empty path or `.`;
- a climate ID that is not a string of digits and capital letters;
- a period hour that YAML reads as a date or timestamp rather than a string (such as
  unquoted `2013-12-10` or `2013-12-10 16:00:00`), with the message "write the hour as
  'YYYY-MM-DD HH:MM', quoted". `"2013-12-10 16:00"` is a string, and so is unquoted
  `2013-12-10 16:00`, which is therefore accepted. Also rejected: an hour that carries a
  UTC offset, or one that is not a whole hour;
- an end that is not later than the start;
- fewer than two variables, repeated variables, or a name that is not a `WeatherVariable`;
- `strong_correlation` or `held_out_fraction` outside (0, 1);
- a non-positive multiplier, sequence length, epoch count, batch size or tree count;
- a `random_state` outside [0, 2³²).

A rejected configuration creates no run folder. The architecture sizes (embedding size, LSTM
units, filters, kernel size, dense width, dropout rates), the optimizer, the loss and the
tracked metrics are constants in `neural_networks.py`. The original notebooks never exposed
them, and changing one changes the published model. The multivariate LSTM reuses the LSTM's
sizes, so a change to them changes both networks. Its covariates, their encoding and their
scaling rule are constants in `weather_covariates.py` for the same reason: they define the
model.

## Run log

```text
2026-09-25 12:35:53 | INFO    | workflow                 | Weather variables from eccc_climate_hourly_observations snapshot snap_bcd9...
2026-09-25 12:35:53 | INFO    | workflow                 | Precipitation from eccc_hly01_observations snapshot snap_82d7..., equal to eccc_climate_hourly_observations's in every hour both observed; hours only one of them observed are not compared
2026-09-25 12:35:53 | INFO    | workflow                 | Timezone America/Toronto (standard offset UTC -5 h) from eccc_station_inventory snapshot snap_633c...
2026-09-25 12:35:53 | INFO    | workflow                 | Climate record 6153301: 98504 hours in the period, 87615 analysed, 2 outliers above 33.2 mm removed
2026-09-25 12:35:59 | INFO    | workflow.stages          | Classifying 87615 cleaned hours by their sigma limits
2026-09-25 12:36:29 | INFO    | workflow.training        | Epoch 1/2: loss 1.2922, precision 0.9430, recall 0.1826, val_loss 0.6790, val_precision 0.9805, val_recall 0.8151
2026-09-25 12:36:59 | INFO    | workflow.stages          | 06_lstm test accuracy 0.8846, macro F1 0.3234
2026-09-25 12:36:59 | INFO    | postprocessing           | Saved model.keras to 06_lstm
2026-09-25 12:37:08 | INFO    | workflow                 | Experiment completed in 1.26 min.
```

These lines come from a 2-epoch verification run against a scratch copy of the store, with
the snapshot IDs shortened here and most lines left out. The labels name the component:
- `workflow`, `workflow.stages`, `workflow.training` (one line per epoch) and
  `workflow.run_support`;
- `postprocessing`.

Records go to the console and to `00_run_logs.log`, and the handlers are removed when the run
ends. Loading and cleaning happen before logging starts, so the workflow logs their outcome
afterwards. TensorFlow 2.18 also prints harmless C++ lines ("NodeDef mentions attribute
use_unbounded_threadpool") on stderr during fitting; `TF_CPP_MIN_LOG_LEVEL=3` hides them.

## Scripts and notebook

Both paper scripts read a completed run chosen by `PAPER_RUN` and never re-train or
recompute. Each has a guarded `main()`, so importing it runs nothing and loads no TensorFlow.
- `scripts/verify_paper.py` prints one `[PASS]`/`[FAIL]` line per claim and exits with
  status 1 if any claim fails. It checks 22 claims:
  - 13 numbers of the paper's notebook: the record, the cleaning, the class proportions and
    the two ADF p-values;
  - 9 numbers of the random-forest report printed by the multivariate project's notebook,
    labelled as not in the paper. A run whose settings disabled the forest skips these and
    says so.
- `scripts/paper_figures.py` renders all six figures in memory, then writes them to
  `paper/figures/`. A missing table or a LaTeX error therefore leaves the folder untouched.
  It refuses a run whose settings disabled the LSTM, and it needs LaTeX.

`paper/REPRODUCE.md` gives the command sequence.

`notebooks/analysis.ipynb` plots one completed run: `RUN_DIR`, or the newest completed run
under `postprocessing.save_path`. It uses `data/inputs/plotting.mplstyle`, which sets
`text.usetex`, so it too needs LaTeX. It has one section per stage:
- **01:** the input record and its missing hours.
- **02:** yearly and monthly boxplots, the seasonal decomposition (period 24 × 365 rows) and
  the autocorrelation.
- **03:** the Spearman heatmap, the strong pairs, and a pairs panel of
  `04_wet_hour_variables.csv`.
- **04:** the class frequency, the yearly and monthly class counts, and the full-record sigma
  scatter.
- **05:** the split sizes and class weights.
- **06–09:** for each classifier, its confusion matrix and the paper's prediction window
  (`paper_figures.TEST_WINDOW_HOURS` test windows from index `TEST_WINDOW_START`: 24 from
  6178), and for the three networks their training curves. A disabled classifier is skipped.
  Section 9 also shows the stage-09 summary and tables 04–06.
- **LSTM with and without covariates:** when both LSTMs ran, their accuracy, macro F1 and
  per-class recall side by side, their two classification reports, and one figure of their
  validation-loss curves, saved as `09_multivariate_lstm/figures/comparison_with_lstm.pdf`.

Like the paper scripts, it reads the run's settings through `completed_run_settings`, so it
refuses a run saved before stage 09 existed. With `RUN_DIR = None` it takes the newest
completed run, so it fails while that run is such an old one.

It saves each figure under `<stage>/figures/` in the run folder. Commit it with its outputs
cleared.

## Related documentation

- [theoretical_background.md](theoretical_background.md): the framework and the formulas the
  code implements, with their caveats.
- [../paper/REPRODUCE.md](../paper/REPRODUCE.md): reproducing the paper's numbers and
  figures.
- [migration.md](migration.md): repository history, data sources and validation records.
- [software_guidelines.md](software_guidelines.md): design rules and review checklist.
