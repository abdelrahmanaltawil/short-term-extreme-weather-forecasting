# Repository migration

On 2026-09-25 this repository was restructured to the algorithm-template design on branch
`restructure/algorithm-template`, and the companion multivariate project was merged into it.
Nothing was committed during the work. This page records:
- the sources and where every original file and notebook function went;
- the history of the data sources;
- the findings, the intended differences and the numerical validation;
- stage 09, the multivariate LSTM, added afterwards on 2026-10-04;
- the publication clean-up of 2026-12-23;
- what was not done.

The check scripts named below (`verify/…`, `baseline/…`, `db_work/…`) ran from the
restructuring session's scratch folder, a temporary directory. They were not copied into
the repository and are not archived anywhere else, so this record cannot be re-run from
them. What remains in the repository to repeat the checks is the test suite and
`scripts/verify_paper.py`.

## Sources

| Source | Revision | Role |
|---|---|---|
| This repository, `short-term-extreme-weather-forecasting` | `5fe87ef` (branch `main`) | `3sigma-str.ipynb`: the published univariate framework (IEEE RTSI 2025) and the canonical LSTM |
| `multivariate-extreme-weather-forecasting` | `52ee662` | The CNN and random forest (`3sigma-str.ipynb`), the Spearman analysis (`Untitled.R`), and an unfinished multivariate notebook |
| `algorithm-template` | `6cdeb9f` | Layout, `doc/software_guidelines.md` and the review checklist (§11) |
| `coordination-paper-draft` | `2dfcbcd` (with its uncommitted working tree) | The closest adaptation of the template. The layout of `workflow.py`, `run_support.py`, `postprocessing.py` and `config.py`, the stage records and the documentation style follow it |
| `rainfall-runoff-copula-modeling` | read during the work; its branch head moved that day, so no single revision is recorded | ECCC rainfall conventions, reading the research store through `research_store`, and the sibling-repository installation |
| `database` (research data store) | `4229b00` plus commit `979d171`, both since merged into the database's `main` | The `eccc_hly01_observations`, `eccc_station_inventory` and new `eccc_climate_hourly_observations` datasets, and `research_store.describe` |

The two merged projects were only read; neither was edited. Their READMEs are archived,
unchanged, in [original-project-readmes.md](original-project-readmes.md). This repository's
history also holds earlier copies of the notebook:
- the conference version, under `IEEE-RTSI 2025 Conference/` (commit `4714f14`);
- a journal version, under `Journal Version/` (commit `90f79f3`).

Commit `c6d8713` replaced them with the root `3sigma-str.ipynb`.

## Old → new locations

### Files of this repository (`5fe87ef`)

| Original | Now |
|---|---|
| `3sigma-str.ipynb` | Removed after its logic was ported (functions below); git history keeps it. Before removal the whole repository was searched for references to it. They remained in four files: the old `README.md` (rewritten); the module docstrings of `scripts/paper_figures.py` and `scripts/verify_paper.py` and a printed claim heading in the latter (all three now name commit `5fe87ef`); and the archived `doc/original-project-readmes.md` (left unchanged, as a record) |
| `README.md` | Rewritten; the original is archived in `doc/original-project-readmes.md` |
| `requirements.txt` | Rewritten with exact pins of the Python 3.12 environment and `-e ../database`; `mlflow` and `seaborn` dropped |
| `.gitignore` | Rewritten from coordination's: `data/results/*`, `mlruns/`, R session files, LaTeX intermediates |
| `LICENSE` | Kept (MIT, byte-identical to the multivariate repository's) |
| `Resources/3Sigma-STR framework.png` | `paper/figures/framework.png` (`git mv`, bytes unchanged) |
| `Results/{Rainfall_Frequency_Distribution,Rainfall_Sigma_Classes,LSTM_Loss,LSTM_Precision,LSTM_Recall,LSTM_Testing}.pdf` | `paper/figures/`, same names (`git mv`, SHA-256 unchanged) |
| `data/inputs/` (the notebook's `data_folder`, never committed) | The research data store; see [Data-source history](#data-source-history) |
| `data/results/mlflow.db` (the notebook's tracking database) | Run folders under `data/results/` |

New files taken from the references, unchanged:
- **From coordination-paper-draft:** `AGENTS.md`, `CLAUDE.md`, `doc/software_guidelines.md`
  and `data/inputs/ploting.mplstyle` (since renamed `plotting.mplstyle`). They are identical to algorithm-template's, except that
  `AGENTS.md` includes the template's then-uncommitted bullet "Inside the program, data has a
  shape…", which coordination had committed.
- **`ruff.toml`:** coordination's, with `target-version = "py312"`.
- **`pytest.ini`:** treats warnings as errors. A probe of every third-party call the project
  makes, in the pinned environment, raised no warning, so it has no `ignore:` line.

### Files of the multivariate repository (`52ee662`)

| Original | Now |
|---|---|
| `3sigma-str.ipynb` | Its CNN and random forest became `neural_networks.build_cnn` and `random_forest.train_random_forest` (functions below). The rest duplicates this repository's notebook |
| `3sigma-str_multivariate.ipynb` | Not ported (see [Not ported](#not-ported-and-why)) |
| `Untitled.R`, lines 13–39 | `helpers/analysis/weather_dependence.py` and stage 03 |
| `Untitled.R`, `pairs.panels` and `corrplot` calls | Section 3 of `notebooks/analysis.ipynb`: the Spearman heatmap and the pairs panel (from `04_wet_hour_variables.csv`) |
| `Results/rainfall_data.csv`, `Results/rainfall_data.xlsx` | Not ported: derived copies of the raw files |
| `Results/Rainfall_Frequency_Distribution.pdf`, `Results/Rainfall_Sigma_Classes.pdf`, `Resources/3Sigma-STR framework.png` | Byte-identical to this repository's copies, which are kept in `paper/figures/`. The multivariate repository has no `LSTM_*.pdf` |
| `Rplot.pdf` | Not ported: a one-page "R Graphics Output" (R 4.4.1) of the R session; the notebook draws the dependence figures from a run |
| `.RData`, `.Rhistory` | Not ported: an R workspace and unrelated personal R history (an exercise on the `USmelanoma` data) |
| `README.md` | Archived in `doc/original-project-readmes.md` |
| `LICENSE` | Identical to this repository's |

### Notebook functions and cells

Both univariate notebooks define the same functions. The multivariate one adds the CNN and
the forest, and gives the two plotting helpers a `hot_encoding` flag.

| Original | Now |
|---|---|
| Parameters cell (`data_folder`, `results_folder`) | `data.*` and `postprocessing.save_path` in `config.yaml` |
| `concat_data` (read and concatenate the monthly CSVs, sort by timestamp) | `preprocessing.load_record`: the station record from the research store |
| `analyze_data` (missing count, `describe()`, time-series and missing-value plots) | `stages.record_summary` and `stages.describe_record` (`02_descriptive_statistics.csv`); the plots are notebook section 1 |
| `clean_data` (`asfreq("h")`, drop missing precipitation, bound Q3 + 29 IQR on wet hours) | `preprocessing.clean_record`; the multiplier is `preprocessing.outlier_iqr_multiplier` |
| `inference`: Pearson heatmap of every numeric column | Not ported (superseded by stage 03) |
| `inference`: ADF test | `record_statistics.stationarity` through `stages.describe_record` (`01_stationarity.csv`) |
| `inference`: yearly and monthly boxplots, `seasonal_decompose`, autocorrelation plot | Notebook section 2 |
| `inference_categorical` (`describe()`, `value_counts`, bar plot, yearly and monthly counts) | `sigma_classification.class_frequency` (`03_class_frequency.csv`); the plots are notebook section 4 |
| `sigma_limits` | `sigma_classification.sigma_limits` and `value_domain.SigmaLimits.classify`, through `stages.classify_hours` |
| `train_lstm_model`: `LabelEncoder` | `value_domain.CLASS_CODES` (the same alphabetical codes, stated explicitly) |
| `train_lstm_model`: `create_sequences`, `to_categorical`, `train_test_split` twice, `compute_class_weight` | `sequence_dataset.build_sequence_dataset` and `balanced_class_weights`; one-hot targets in `neural_networks.train_network` |
| `train_lstm_model`: model, compile, fit | `neural_networks.build_lstm`, `train_network`, through `stages.train_lstm` |
| `train_cnn_model` | `neural_networks.build_cnn`, `train_network`, through `stages.train_cnn` |
| `train_tree_model` | `random_forest.train_random_forest`, through `stages.fit_random_forest`; its printed report is `08_random_forest/04_classification_report.csv` |
| `plot_training_metrics` | Notebook sections 6–7 (`plot_training_history`), from `01_training_history.csv` |
| `model_confusion_matrix` | `evaluation.evaluate` (`03_confusion_matrix.csv`); the plot is in the notebook |
| `plot_rainfall_category_predictions` | `02_test_predictions.csv`; the plot is the notebook's `plot_prediction_window`. The `hot_encoding` flag became two paths: networks convert probabilities to codes before `evaluate` |
| Calling cells "Raw Data – Rainfall Hourly" | Stages 01 and 02 |
| Calling cells "With no Zeros" | The `raw_wet_hours` statistics and the ADF test of the cleaned wet hours (stage 02) |
| Calling cell "Hourly Rain no zeros + sigma limits" | Stage 04; its full-record scatter is in notebook section 4 |
| mlflow cells (LSTM; CNN and forest in the multivariate notebook) | Stages 06–08 in `run_study`; the run folder replaces mlflow tracking, and `model.keras` / `model.joblib` replace mlflow's model logging |
| "Publication Plot (PDF)" cells (rcParams, classes histogram, sigma classification, loss, precision, recall, testing) | `scripts/paper_figures.py` |
| Unused imports (`MinMaxScaler`, `GaussianProcessRegressor` and its kernels, `mean_absolute_error`, `mean_squared_error`, `tikzplotlib`, commented out) | Dropped |

### Not ported, and why

- **The multivariate notebook's cleaning** (`3sigma-str_multivariate.ipynb`, `clean_data`
  with `feature_cols`):
  - It drops every hour in which any listed variable is missing or zero, so it removes every
    dry hour.
  - Its outlier bound uses whichever variable the loop visited last.
  - Its calling cells fail (`TypeError: clean_data() got an unexpected keyword argument
    'rain_col'`), and it trains nothing new.

  The analysis it aimed at is the R script's, which stage 03 ports. Stage 09, the
  multivariate LSTM, is a new design, not a port of this notebook, which trained nothing new
  (see [Stage 09](#stage-09-multivariate-lstm-2026-10-04)).
- **mlflow and seaborn.** Run folders replace mlflow tracking, and the plots use matplotlib.
- **The R session files** `.RData` and `.Rhistory`, and `Rplot.pdf` (see above).
- **The derived `rainfall_data.csv` and `.xlsx`.**
  - The CSV is byte for byte the concatenation of the 156 monthly files (SHA-256
    `dd44b1df…519e`). The concatenation written back with `to_csv(index=False)` gives the
    same bytes, and `DataFrame.equals` holds.
  - The spreadsheet is a copy of the same table; it was not compared cell by cell.
- **The Pearson heatmap** of `inference()`. It was plot-only, over every numeric column of
  the cleaned CSV table, the file's year, month and day columns included; the Spearman stage
  supersedes it.

## Data-source history

The data moved three times, each time at the user's request. At every step the published
record was reproduced exactly.

### 1. ECCC bulk CSVs (the published study)

The notebooks read ECCC's bulk "climate hourly" files for station 6153301 from
`./data/inputs`:
- 156 monthly files, `en_climate_hourly_ON_6153301_MM-YYYY_P1H.csv`, 2013-01 to 2025-12;
- 113,952 hourly rows and 30 columns;
- precipitation observed from 2013-12-10 16:00 to 2025-03-06 23:00, with 26,335 hours
  missing in the file span;
- every file starts with a UTF-8 BOM and uses CRLF line endings.

The files were never committed to either repository. The user's backup folder holds them.
In the first restructuring step they were copied unchanged into
`data/inputs/raw_data/eccc_climate_hourly/6153301/` (156 of 156 SHA-256 equal; per-file
manifest `3ac05d0b…314c`), and the new pipeline read them there.

### 2. Research store for precipitation (HLY01) and the station's timezone

The user asked that data be read from the research store wherever the store held them. It
held two relevant datasets:
- `eccc_hly01_observations.precipitation_amount_1h`, ECCC element 262 in tenths of a mm,
  scaled by 0.1 (snapshot `snap_07ef2a40…`);
- `eccc_station_inventory`, which gives the timezone America/Toronto (snapshot
  `snap_a044db04…`).

The other nine variables were not in the store and stayed on the CSVs. Evidence
(`verify/check_equivalence.py` and the independent `verify/independent_equivalence.py`):
- **Exact match.** HLY01, labelled LST = `time_start` − 5 h and rounded to 0.1 mm, equals
  the CSV on all 87,617 observed hours, 7,132 wet ones included. Before rounding, 2,366
  values differ in the last binary digit, by at most 7.1e-15.
- **Control.** The same series shifted by one hour does not match.
- **Coverage in the period.** HLY01 has 87,968 hourly rows there: 87,617 observed and 351
  flagged `M`. The other 10,536 hours have no row, and the missing pattern equals the
  CSV's. The same query also returns 5- and 15-minute rows, which are dropped.
- **Outside the period.** HLY01 holds 83,460 observed hours before the period and 1,656 after
  it, the last at 2025-05-15 00:00 LST. Of the earlier hours, 8,191 (460 wet) fall between
  2013-01-01 and the period start, where the CSVs have no precipitation. No value anywhere is
  above 100 mm or negative. The store documents archive status R before 2013-12-10 and
  automatic assessment Q after, which is exactly where the public CSV precipitation starts.
  The analysis period therefore became a setting whose default is the paper's observed span.
- **Daylight saving.** Every 12-hour window around the 22 daylight-saving changes from 2014
  to 2024 equals the CSV. Synthetic UTC hours around the 2014, 2019 and 2024 changes give a
  continuous LST clock.
- **Not used.** `eccc_hly03_observations` is a different series and does not match. HLY01's
  2 m wind elements are different quantities from the climate-hourly 10 m wind, so they were
  not substituted.

### 3. Research store for every variable (climate-hourly)

The user then chose to add ECCC's climate-hourly observations to the store, so that every
variable comes from it. In the database repository, on the local branch
`feature/eccc-climate-hourly` (committed as `979d171`, since merged into its `main`):
- **The dataset.** `eccc_climate_hourly_observations` is a wide, replace-mode dataset fetched
  from the MSC GeoMet OGC API `climate-hourly` collection. Wind direction is stored in
  degrees (the source's tens × 10), and a calm wind stores no direction.
- **Timing.** Each row is the hour ending at `LOCAL_DATE`, so `time_end` in UTC equals the
  publisher's `UTC_DATE`.
- **Tests.** The database suite passes: 140 tests.
- **The full record of 6153301.** It was fetched in 27 settled yearly windows (54 requests),
  225,689 records from 2000-08-17 17:00 to 2026-08-31 23:00 LST. The manifest is
  `20260925T081258Z_6a06a98ed15f.tsv`.
- **Scratch ingest.** The record was ingested into a scratch store, snapshot
  `snap_bcd96b95…`: every window reconciled, 0 records quarantined, `doctor --verify-all`
  clean, and a re-ingest returned the same snapshot.
- **Live ingest.** The user ingested the same manifest into the live store on 2026-09-28,
  snapshot `snap_79a496ff…`, and a repeated ingest on 2026-10-03 EDT printed the same
  snapshot; see [Live store, 2026-09-28](#live-store-2026-09-28).

**Validation against the 156 bulk CSVs** (`db_work/validate_full.py`), joined on the LST
label `time_end` − 5 h:
- **Missing hours.** The store holds 111,741 of the CSVs' 113,952 hours, and no hour the
  CSVs lack. Of the 2,211 hours the API does not serve, 2,190 are blank in the CSVs too
  (mostly the outage from 2017-10-30 to 2018-01-10). The other 21 have CSV values:
  2015-05-25 14:00 to 05-26 09:00, and 2022-04-22 19:00.
- **Values.** Every "equal" below is an exact float match:

| Variable | Equal | Differ | Store only | CSV only | Both missing |
|---|---:|---:|---:|---:|---:|
| air temperature | 96,836 | 0 | 7,190 | 21 | 9,905 |
| dew point temperature | 93,931 | 0 | 7,190 | 21 | 12,810 |
| relative humidity | 101,577 | 0 | 7,190 | 21 | 5,164 |
| precipitation | 87,307 | 0 | 15,381 | 310 | 10,954 |
| wind direction (store ÷ 10) | 81,305 | 0 | 5,776 | 30 | 26,841 |
| wind speed | 103,793 | 659 | 7,190 | 21 | 2,289 |
| visibility | 0 | 0 | 0 | 0 | 113,952 |
| station pressure | 104,368 | 0 | 7,190 | 21 | 2,373 |
| humidex | 15,180 | 0 | 1,436 | 17 | 97,319 |
| wind chill | 16,086 | 0 | 756 | 0 | 97,110 |

- **The repository's CSVs end early.** They are blank from 2025-03-07 00:00, the 7,190
  "store only" hours of most variables; they were apparently downloaded around then.
- **July 2022 revision.** ECCC revised 2022-07-08 14:00 to 2022-07-20 15:00:
  - 289 hours now have precipitation missing (flag M), where the CSV had values. Nine of them
    are wet, 32.8 mm in total. HLY01 equals the CSV on all 289.
  - 9 hours are now reported calm, where the CSV had 3 km/h and a direction.
- **Light winds.** In 650 hours the CSV has 0 km/h and no direction, and the API has 1 km/h
  (267 hours) or 2 km/h (383 hours). By month: 2013-01 105, 2018-07 16, 2018-08 176,
  2018-09 137, 2018-10 131, 2018-11 85. Of those hours:
  - 545 fall inside the paper span;
  - in 519 the API gives a direction;
  - in 131, all in 2018 at 1 km/h, it reports calm.
- **2024-10.** In 97 hours both sources flag wind speed M; only the API gives a direction.
- **Flags.** All ten flag columns agree, except precipitation in the 289 revised hours.

**The deciding comparison** is over the paper span (98,504 hours):

| | Climate-hourly | CSV = published |
|---|---|---|
| Observed / wet hours | 87,307 / 7,123 | 87,617 / 7,132 |
| Raw wet mean / std | 1.204170 / 2.064250 | 1.207249 / 2.067983 |
| Sigma limits | 3.13230 / 5.07216 / 7.01202 | 3.13955 / 5.08356 / 7.02757 |
| Class counts | 80,184 / 6,543 / 316 / 262 | 80,485 / 6,548 / 318 / 264 |

The climate-hourly service no longer returns 310 of the paper's observed hours: the 289
revised hours and the 21 it does not serve. Where both have a value, all 87,307 hours are
equal bit for bit, and rounding changes none of them.

Against HLY01, over the whole overlap: 172,423 hours are observed in both, all equal after
rounding HLY01 to 0.1 mm; 289 are observed in HLY01 only (the July 2022 window) and 23 in
climate-hourly only (2025-05-15, outside the span). The join is HLY01 `time_start` =
climate-hourly `time_end`. The unshifted join matches only 558 of 12,027 non-zero hours.

**Decision.** Following the rule the user set, precipitation stays on HLY01 and every other
variable comes from climate-hourly.

**The swap** (`verify/run_all.sh`, 233 PASS, 0 FAIL):
- the CSV reader was removed;
- `load_record` reads the inventory, then climate-hourly, then HLY01, and refuses to run if
  the two datasets' precipitation differs in any hour both observed;
- `data/inputs/raw_data/` and an uncommitted `.gitattributes` were deleted, after all 156
  files were matched by SHA-256 against the backup folder;
- the scratch store also received HLY01 for 6153301, by ingesting only that station's lines
  of the 22 live P2004–P2025 raw files with the real ingester (`db_work/add_hly01_6153301.py`,
  snapshot `snap_82d74b0d…`). The result equals the live HLY01 on all 1,274,328 rows and
  every column.

**The hour-labelling finding.** The database's data review found that the store files HLY01
precipitation one hour late: its slot H holds the hour ending at H LST, but is keyed as
[H, H+1). The evidence came from three directions:
- at rain onsets in the bulk CSVs, relative humidity jumps between the H−1 and H readings;
- 125 of 128 onsets line up with HLY03, whose hours ECCC documents as hours ending;
- in the live store, HLY01 is non-zero one stored hour after 341 of 388 HLY03 onsets.

The new dataset keys each row as the hour ending at its label. HLY01's registry now documents
the defect, pending a controlled replacement. This project had matched the paper because it
labelled HLY01 by `time_start`; it now reads HLY01 with `PRECIPITATION_DELAY` = 1 h. If
either dataset's clock moves, the two disagree in hours both observed, and the agreement
check stops the run.

**Dataset names became constants.** After the swap, the three dataset names were still
settings (`data.sources`), but the loader works only with these datasets' variable names,
units, clocks and resolution, so naming another could not change the result. The final
review found that pointing the precipitation setting at climate-hourly made the loader
compare climate-hourly with itself, shifted by an hour, and refuse with a misleading
message. The names are now constants in `src/preprocessing.py` (`OBSERVATIONS_DATASET`,
`PRECIPITATION_DATASET`, `STATIONS_DATASET`), beside the delays `OBSERVATIONS_DELAY` = 0 and
`PRECIPITATION_DELAY` = 1 h, and `data.sources` is refused as an unknown key.

## Findings

- **Windows span gaps.** 2,924 of 87,583 windows (3.3 %) cross missing hours: 2,668 in
  training, 128 in validation, 128 in test. The longest reaches 8,795 hours inside training.
  Share of the period's hours kept per year: 2017 83 %, 2019 36 %, 2020 63 %; every other
  full year 96 % to 99.9 %. The period holds only the last 512 hours of 2013 (511 kept) and
  the first 1,560 of 2025 (all kept). (See
  [theoretical_background.md](theoretical_background.md), Section 10.)
- **The third sigma limit bounds no class.** Hours above $L_3$ keep the initial "3 sigma"
  label.
- **Alphabetical class codes.** The LabelEncoder's codes are alphabetical, and the CNN and
  the forest read them as numbers, so the order is part of the published models.
  `value_domain.CLASS_CODES` states it.
- **The published LSTM run is not in the notebook.** The STR notebook's LSTM cell has no
  execution count, and its saved output stops at "Epoch 1/10". The published LSTM figures
  came from an unseeded 200-epoch run of May 2025 that left no other record (see
  [Publication clean-up](#publication-clean-up-2026-12-23)).
- **The CNN's only recorded run used 3 epochs** (multivariate notebook, cell 35). The
  configuration ships 200, the value the LSTM used.
- **The published random-forest report reproduces exactly:** accuracy 0.8962 (printed
  0.90); recall 0.38 / 0.26 / 0.06 / 0.94 and support 641 / 27 / 35 / 8,056 for 1, 2 and 3
  sigma and No-Rainfall.
- **The removed outliers** are 2020-07-10 20:00 (37.1 mm) and 2024-07-15 12:00 (48.8 mm).
  The training targets start at 2013-12-12 00:00 and the test targets run from 2024-03-06
  15:00 to 2025-03-06 23:00.
- **The "raw hours 113,952 / missing 26,335" of the notebooks** were artefacts of the file
  span (2013-01 to 2025-12). A run now counts the period's hours: 98,504, of which 10,887 are
  missing.
- **HLY01's representation.** HLY01 stores tenths × 0.1, so 2,366 of the paper's values come
  back one binary digit away from the published decimal. Rounding to 0.1 mm restores them.
  Climate-hourly needs no rounding (0 values change).
- **The API's record has changed since the paper.** Section 3 above gives the 310 missing
  hours, the July 2022 revision and the light-wind conventions. The registry's limitations
  note for the new dataset first described only July 2018; it now states the full record
  (see [Live store, 2026-09-28](#live-store-2026-09-28)).
- **The ADF p-value's last digits depend on the statsmodels release.** The STR notebook
  printed 2.076349431611963e-14, the multivariate notebook 2.0763494316140706e-14, and
  statsmodels 0.14.6 gives 2.0763494316117454e-14. `verify_paper.py` checks it within a
  relative 1e-6.
- **Reading floats back.** pandas' default CSV float parser is not correctly rounded in the
  last digit. Exact comparisons of saved tables need `float_precision="round_trip"`, which
  the paper scripts and the notebook use.
- **The unstable sort in `concat_data`** was harmless only because the timestamps are
  unique.
- **Visibility is never reported** at this automatic station, so the dependence stage drops
  it, as R did.
- **Humidex and wind chill never overlap** (humidex only at 20 °C or above, wind chill only
  at 0 °C or below), so their correlation is undefined, as in R.
- **Log noise.** TensorFlow 2.18 prints harmless C++ "NodeDef mentions attribute
  use_unbounded_threadpool" lines on stderr; `TF_CPP_MIN_LOG_LEVEL=3` hides them.

## Intended differences

Each was checked to leave the published numbers unchanged, except where the entry says
otherwise.

1. **Seeded, deterministic networks.** TensorFlow op determinism and
   `keras.utils.set_random_seed(random_state)` run right before each network is built. The
   originals were unseeded, so the published LSTM figures cannot be reproduced exactly.
2. **CNN input.** The original added the channel axis to the data and passed `input_shape=`
   to `Conv1D`. The new code uses `keras.Input((L,))` followed by `Reshape((L, 1))`.
   Weights, history and probabilities are bit-identical, and the parameters are the same
   17,028. The saved CNN reads the same `(n, 32)` windows as the LSTM, and its layer list
   gains a `Reshape`.
3. **Class codes are explicit** (`CLASS_CODES`) instead of fitted by a LabelEncoder. They
   are the same codes.
4. **Balanced class weights raise when a class is missing** from the training targets,
   instead of shifting the weights onto the wrong codes.
5. **Classification report.**
   - `zero_division=0` gives the default's values without its warning.
   - Rows are listed in intensity order, but the averages are summed in code order, so the
     weighted-average F1 equals the original's to the last bit. Summing in intensity order
     had changed its last digit.
   - The validation windows remain unused by the forest.
6. **Strong pairs.** Each unordered pair is listed once, without the diagonal. R's printout
   listed each pair twice, and near-1 self pairs through rounding. An undefined correlation
   is saved as an empty cell, never as a number.
7. **Data source.**
   - Precipitation comes from HLY01, relabelled one hour later and rounded to 0.1 mm. It
     equals the published record in every hour.
   - The other variables come from ECCC's climate-hourly service. Wind direction is in
     degrees, and calm hours have no direction.
   - The Spearman matrix therefore differs from R's in the 20 cells that involve a wind
     variable, by at most 0.005444; every other cell matches to 3.3e-16 (table below).
8. **The analysis period is a setting.** Its default is the paper's observed span, and the
   input-record counts describe that period (see Findings).
9. **Run folders replace mlflow.**
   - The models are saved as `model.keras` and `model.joblib`.
   - The plots moved to the notebook, which reads saved tables, and seaborn is gone.
   - Training logs one line per epoch instead of Keras' progress bar.
10. **Table layout.**
    - A new `01_input_record/03_missing_hours.csv` feeds the notebook's missing-hours plot.
    - The forest's tables are numbered `02`–`04`, like the networks'.
    - The stationarity series are named `cleaned` and `cleaned_wet_hours`.
    - The hourly classes table holds `time, rainfall_class` only.
11. **Validated boundaries.** The settings are validated once, and the store record is
    checked before a run folder exists: units, repeated hours, the timezone and the
    agreement of the two precipitation sources.
12. **Figures.** `paper_figures.py` draws with the notebook's publication styling, but
    without pyplot, and saves the PDFs without a creation date. Drawing one run twice
    therefore gives the same bytes.

## Numerical validation record

**Baseline.** `baseline/capture_baseline.py` executed the original notebooks' function
definitions verbatim, with only the mlflow and seaborn lines removed. It ran them on the raw
CSVs and called them the way the notebooks did. The 2-epoch LSTM and CNN runs used a fixed
Keras seed and op determinism. `baseline/spearman_baseline.R` ran lines 13–39 of
`Untitled.R` verbatim, changing only the input path and adding the output files. The harness
ran in the project's `.venv` (TensorFlow 2.18.0, Keras 3.10.0, NumPy 2.0.2, pandas 2.3.0),
and every comparison below uses that baseline.

**Core implementation** (`verify/run_all.sh`, 91 PASS, 0 FAIL):
- the raw record, the cleaned index and the precipitation are bitwise equal;
- the outlier bound is exactly 33.2, with 2 outliers;
- the limits, the class counts and the per-hour classes are exact;
- both ADF tests are exact;
- the Spearman matrix matches R within 4.4e-16, with R's NaN pattern and pair counts, 7,132
  rows and 6 strong pairs;
- the splits are 70,066 / 8,758 / 8,759, and the test SHA-256s and class weights are exact;
- the forest's predictions and accuracy are exact;
- the 2-epoch LSTM and CNN are bit for bit equal: weights, history and probabilities;
- an end-to-end `workflow.main()` run took about 1.3 minutes.

**Independent verification, round 1** (`verify/independent_equivalence_round1.py`, 20
checks, all PASS; round 2 rewrote the script as `verify/independent_equivalence.py`):
- the original functions were exec'd from the notebook text and compared with the new code;
- the original training functions, rebuilt the same way, reproduce the baseline;
- the saved models reload and reproduce their predictions;
- 19 invalid configurations or records raise before any run folder exists;
- failed and interrupted runs keep the completed tables.

It raised 12 issues: nine were fixed, one was reworded, one was kept, and one (the missing
test suite) was taken up later; see [Review issues](#review-issues-and-how-they-ended). The
first was the forest's weighted F1, which differed from the original by 1.1e-16 because the
classes were summed in another order.

**Store revision, precipitation from HLY01** (`verify/run_all.sh`, 172 PASS, 0 FAIL):
- store precipitation equals the CSV bit for bit on every period hour, and every published
  number above still holds;
- the forest's report equals scikit-learn's report computed the original way, weighted
  average included;
- synthetic failure paths with a patched `research_store`:
  - a missing store, an empty result, a wrong unit or repeated hours raise;
  - so do a bad inventory, an unknown timezone, and a change of standard offset (tested
    with America/Dawson 2020);
  - so do CSVs that miss the period.

**Independent verification, round 2** (35 PASS and 1 FAIL, then 9 PASS on rerun):
- the FAIL was a bug in the checker's own script, fixed and rerun;
- it confirmed every published number again, the daylight-saving behaviour and the 33
  failure paths;
- it flagged the missing test suite, and four low items that the swap fixed: the "no data"
  guard, the read-only wording, the daylight-saving comment, and repeated column-name
  literals.

**Paper scripts:**
- `scripts/verify_paper.py` passes 22 of 22 claims on the development run.
- `scripts/paper_figures.py`:
  - `Rainfall_Frequency_Distribution.pdf` and `Rainfall_Sigma_Classes.pdf` equal the
    published PDFs in every PDF object except the document-information block (which names
    Matplotlib 3.10.8 instead of 3.10.3 and has no creation date);
  - the four LSTM figures match the notebook's publication cells run verbatim on the same
    data, byte for byte apart from the metadata. Their curves differ from the published
    ones, because the development run trained for 2 epochs;
  - `tests/test_scripts.py`: 9 passed (13 tests in the final suite).

**Notebook.** `notebooks/analysis.ipynb`, executed as a copy against a completed run, gave 17
figures with no errors or warnings. With the CNN disabled it skipped that section and gave 14
figures.

**The swap to climate-hourly** (`verify/run_all.sh`, 233 PASS, 0 FAIL, against a scratch
store holding climate-hourly, HLY01 and the inventory):
- **Precipitation.** It equals the CSV on all 98,504 period hours, and climate-hourly
  precipitation equals HLY01 in all 87,307 hours both observed.
- **Published numbers.** 87,617 observed, 7,132 wet, bound 33.2, 2 outliers, 87,615 / 7,130
  analysed. The sigma limits, class counts and proportions, both ADF tests, the splits and
  SHA-256s, the class weights, the forest's predictions, report and confusion matrix, and
  the seeded 2-epoch LSTM and CNN hashes all match the original baseline bit for bit.
- **The other variables.** The non-wind variables equal the CSV in every hour both have, and
  on all 7,132 wet hours.
- **End to end.** `workflow.main()` with 2 epochs completed in 1.27 minutes. Its
  `data_sources` names climate-hourly `snap_bcd96b95…`, HLY01 `snap_82d74b0d…` and the
  inventory `snap_633cc5a5…`.
- **Scripts and notebook.** `verify_paper.py` passes 22 of 22 claims on that run, and the
  notebook runs.
- **Failure paths.** They now fake all three datasets. Each of these raises before a run
  folder exists:
  - an HLY01 with rows but no values;
  - a corrected HLY01 clock;
  - one revised value;
  - a wind unit in tens of degrees.
- **Spearman.** The matrix differs from R only in these cells. With the CSV's wind values
  put back, the matrix equals R's within 1e-12, with equal counts:

| Pair | R | Store | Difference | Pairs (R → store) |
|---|---:|---:|---:|---|
| temperature × wind direction | 0.103655477 | 0.104000352 | +3.449e-04 | 5,755 → 5,789 |
| temperature × wind speed | −0.198631434 | −0.197634749 | +9.967e-04 | 7,121 |
| temperature × wind chill | 0.933705382 | 0.934005887 | +3.005e-04 | 1,158 → 1,160 |
| dew point × wind direction | 0.064462738 | 0.065388817 | +9.261e-04 | 5,502 → 5,536 |
| dew point × wind speed | −0.224088633 | −0.222945550 | +1.143e-03 | 6,786 |
| dew point × wind chill | 0.864450929 | 0.865169746 | +7.188e-04 | 1,122 → 1,124 |
| relative humidity × wind direction | −0.299632898 | −0.294188864 | +5.444e-03 | 5,502 → 5,536 |
| relative humidity × wind speed | −0.063045833 | −0.061093474 | +1.952e-03 | 6,786 |
| relative humidity × wind chill | 0.264464984 | 0.268106954 | +3.642e-03 | 1,122 → 1,124 |
| precipitation × wind direction | −0.139169142 | −0.141244026 | −2.075e-03 | 5,760 → 5,794 |
| precipitation × wind speed | 0.090744706 | 0.090700547 | −4.416e-05 | 7,127 |
| precipitation × wind chill | 0.088435750 | 0.086252889 | −2.183e-03 | 1,158 → 1,160 |
| wind direction × wind speed | −0.166690562 | −0.170043198 | −3.353e-03 | 5,760 → 5,789 |
| wind direction × station pressure | −0.109345555 | −0.106957088 | +2.388e-03 | 5,760 → 5,794 |
| wind direction × humidex | 0.057222007 | 0.060018828 | +2.797e-03 | 464 → 466 |
| wind direction × wind chill | 0.173345658 | 0.174939110 | +1.593e-03 | 1,158 → 1,159 |
| wind speed × station pressure | −0.120738989 | −0.119930271 | +8.087e-04 | 7,127 |
| wind speed × humidex | −0.005905460 | −0.006086673 | −1.812e-04 | 573 |
| wind speed × wind chill | −0.461667729 | −0.464458325 | −2.791e-03 | 1,158 → 1,160 |
| station pressure × wind chill | −0.209208035 | −0.206245041 | +2.963e-03 | 1,158 → 1,160 |

The shifts come from 44 wet hours whose wind values differ:
- 39 hours from 2018-08 to 2018-11, where the files have 0 km/h and no direction and the API
  has 1–2 km/h:
  - 21 at 2 km/h with a direction;
  - 7 at 1 km/h with a direction;
  - 9 at 1 km/h reported calm;
  - 2 at 1 km/h with a wind chill.
- 5 hours in 2024-10, where wind speed is missing in both and only the API gives a
  direction.

Together they add 34 direction values and 2 wind-chill values, and change 39 wind speeds.
The same six strong pairs remain.

**Final reviews.** Three reviews read the finished code and documentation: conformance to
the guidelines (3 medium and 11 low findings), numerical fidelity (no numerical defect; four
low robustness or documentation issues) and the documentation (13 issues, none changing a
published number). The numerical review reran the shipped settings with 2 epochs against the
scratch store and matched the original baseline in 65 checks; its 2 other checks compared
float32 probabilities read back from CSV as float64, and they equal the baseline once cast
back to float32. It also probed a missing
store, an unknown station, a rainless period, a real interrupt during LSTM training and
disabled classifiers, all handled as documented. The fixes that followed:
- the dataset names became constants (see [Data-source history](#data-source-history));
- a dataset not yet ingested, or a period outside its stored record, raises a `ValueError`
  that names the dataset and points to the ingest or to `data.period`, instead of the
  store's bare `LookupError`;
- `verify_paper.py` still checks the paper's claims when the forest is disabled;
- the standard offset is checked on exactly the days the period's hours touch; it had
  checked up to two days past the end;
- the metadata records the research store's version, commit and dirty state;
- one reader pair (`run_support.read_table`, `read_summary`) and constants for the run
  record file names replaced copies in the scripts;
- `latest_completed_run` orders runs named in the same second by their recorded start time;
- `tests/test_scripts.py` holds its hand-built run to the layout of a run the workflow wrote,
  and the fake store refuses a dataset or period it does not hold, as the real one does;
- the documentation corrections recorded here and in the other pages.

Results after the fixes, on the development Mac:
- `python -m ruff format --check .` and `python -m ruff check .` are clean.
- `python -m pytest` gives 434 passed, with warnings as errors. Earlier, 8 deliberate
  defects patched into the code (the two clock delays, the rounding, a daylight-saving-aware
  offset, a wrong quantile, a wrong split share, strict class boundaries, Pearson for
  Spearman) each made the suite fail.
- `verify/run_all.sh` exits 0 with 230 PASS and 0 FAIL. Its fresh 2-epoch run
  (`Extreme rainfall forecasting -- 20260925_123553 -- 0cdc`) still matches the original
  baseline bit for bit (the record, classes, ADF tests, splits, forest, and the LSTM and CNN
  hashes), and its Spearman matrix differs from R's only in the 20 wind cells above.
- `verify_paper.py` passes 22 of 22 claims on that run. The notebook, executed against it,
  draws 17 figures. `paper_figures.py`, redirected to a scratch folder, redraws the two data
  figures equal to the published PDFs in every object except the document-information
  block.

### Review issues and how they ended

The two independent reviews raised these points against the ported code.

| Issue | Outcome |
|---|---|
| Weighted-average F1 differed from the original in the last digit | Fixed: scored in code order |
| Read-only wording overstated what raises | Fixed: the docstrings state exactly what raises and what does not |
| An hour could be both analysed and removed | Fixed: `CleanRecord` refuses it |
| An empty path was accepted as `.` | Fixed: empty and `.` paths are refused |
| A one-field wrapper around `WeatherDependence` | Removed |
| Precipitation stored twice for the class table | Removed: the table holds classes only |
| Two ways to name a model's folder | Unified. The final review found the forest's field always equal to `FOREST_FOLDER`, so only `NetworkResult` has a `folder` field now (`LSTM_FOLDER` or `CNN_FOLDER`, and since stage 09 `MULTIVARIATE_LSTM_FOLDER`) |
| Magic strings for series names; `describe` returned a dict | Fixed: `RecordSeries` and `DescriptiveStatistics` |
| Probability column names made in two places | Fixed: one mapping, now `stages.PROBABILITY_COLUMNS` beside the table it names (at first a `RainfallClass` property) |
| An empty table was skipped | Fixed: written header-only |
| The "no data" guard counted rows, not values | Fixed: it counts observed values |
| The daylight-saving comment was wrong | Fixed |
| `"time"` and `"rainfall_class"` repeated as literals | Fixed: `TIME_INDEX` and `CLASS_COLUMN` |
| `assess_weather_dependence` and `prepare_sequences` only unpack settings and log | Kept, as in coordination |
| No `preprocessing` logger | Kept: loading runs before logging exists, and the workflow logs its outcome |
| No test suite | Fixed: `tests/`, 434 tests (see the final reviews above) |
| The store snapshot cannot be pinned | Open: the metadata records it |
| The research_store and tzdata versions are not recorded | Partly fixed: the metadata records `research-data-store`'s version and its repository's commit and dirty state (`research_store_commit`, `research_store_git_dirty`). The tzdata version is still not recorded; the conversion uses Python's zoneinfo, which agrees with the store's for America/Toronto |

### Live store, 2026-09-28

The user ran the live ingest on 2026-09-28 at 13:41 EDT (17:41 UTC), with the manifest
`20260925T081258Z_6a06a98ed15f.tsv`. That command was not recorded. It was equivalent to
the repeated ingest's below, and to the general form in
[../paper/REPRODUCE.md](../paper/REPRODUCE.md#the-research-data-store). Times here are EDT (UTC−4) unless marked
UTC; the database's ingestion report gives the same checks in UTC, where the evening of
2026-10-03 EDT is 2026-10-04.
- **Snapshot.** `eccc_climate_hourly_observations` snapshot
  `snap_79a496ff47a1448da3a09bbda6a7ce94`, committed 2026-09-28 13:41:14.554 -04:00
  (17:41:14 UTC), run `run_aeb9e44fd6b84699a9ae2a90d52c3b6d`. It is the dataset's only
  snapshot in the live store.
- **Contents.** 52 fragments, 225,689 rows, 0 rejections. The rows cover 6153301 from
  2000-08-17 17:00 to 2026-08-31 23:00 LST.
- **Identity.** These three values equal the scratch rehearsal's (`snap_bcd96b95…`):
  - the ingester version `1+selection.7a77b0c953d837ef5ee8ec54adc03c85e577c57b7b382405e00f06ff1e620dcb`,
    whose suffix fingerprints every response in the manifest;
  - the registry SHA-256 `88861b99aadeb4ed16b3a375a504868dfba23e0e45e9da6eaecaa7aba30e6a57`;
  - the dataset digest `f94893c97082a59e27f7edcd45e1a0260c4492e3703a9a5010fcd568d1634053`.

  So the live snapshot was built from the same bytes under the same declarations. The
  scratch store no longer exists; the database's ingestion report
  (`docs/ingestion-reports/2026-09-25-eccc-climate-hourly.md`) holds the rehearsal's values
  beside the live ones.
- **Repeated ingest, 2026-10-03 23:14 EDT (2026-10-04 03:14:23 UTC).** The user re-ran
  the ingest in the database repository root (the command is broken for reading):

  ```bash
  ../short-term-extreme-weather-forecasting/.venv/bin/research-store ingest eccc_climate_hourly_observations \
    ResearchDataStore/downloads/eccc_climate_hourly_observations/20260925T081258Z_6a06a98ed15f.tsv \
    --publisher-vintage 'MSC GeoMet climate-hourly (pygeoapi 0.20.0), retrieved 2026-09-25'
  ```

  It printed
  `snap_79a496ff47a1448da3a09bbda6a7ce94` again, with nothing on stderr, and the store
  still held 1 run, 1 snapshot and 52 fragments of the dataset. So repeating the ingest
  adds no run, snapshot or fragment on the live store, as on the scratch store. Its only
  catalogue write re-registered the registry, at 03:14:22 UTC, before the database's
  limitations note was corrected (23:22 EDT), so the catalogue's `spec_json` keeps the
  note's old wording.
- **Read-only checks, 2026-10-03 EDT.**
  - `research-store doctor --verify-all`, run at 23:19 EDT (2026-10-04 03:19 UTC), after
    the repeated ingest, exited 0. It re-hashed all 52,893 committed fragments of the
    store: 0 failed, 0 missing, 0 unreferenced, registry SHA-256 `88861b99…6a57`. Its one
    note is about another dataset: `eccc_dly04_observations` is declared ready but has
    never been ingested. The ingestion report's Validation section records the full
    output.
  - `preprocessing.load_record` with the shipped configuration read climate-hourly
    `snap_79a496ff…`, HLY01 `snap_07ef2a40…` and the inventory `snap_a044db04…`, and
    passed the agreement check. It gave 98,504 period hours, 87,617 of them observed and
    7,132 wet: the published counts.

#### Official full run against the live store

The author ran the configuration shipped at the time, before stage 09, unchanged
(`python src/workflow.py`) on 2026-10-03 EDT: run
`Extreme rainfall forecasting -- 20261003_234741 -- 7091`, status `completed`, 114.16 min
on an Apple M1 Max.
- **Data.** Its `data_sources` name the live snapshots: climate-hourly
  `snap_79a496ff47a1448da3a09bbda6a7ce94`, HLY01 `snap_07ef2a40d5de49f88031d65d80332550`
  and the inventory `snap_a044db0435784c3fa1adde9467d25bb3`.
- **Code.** All 20 source files its metadata hashed at start-up equal the files of commit
  `3d769cb`; the run itself records `5fe87ef` with a dirty tree, because it started before
  that commit.
- **Paper.** `PAPER_RUN=<run> python scripts/verify_paper.py` printed ALL PASS on the 22
  claims.
- **Results.** Test accuracy 0.8551204475396735 (LSTM), 0.8254366936864939 (CNN) and
  0.8962210297979222 (forest); macro F1 0.3693 / 0.2807 / 0.3621. LSTM recall: No-Rainfall
  0.887, 1 sigma 0.516, 2 sigma 0.296, 3 sigma 0.229.
- **Determinism.** Every model's accuracy, macro F1 and per-class recall equals, to the last
  digit, a full 200-epoch run of the same code on 2026-09-25 against the scratch store
  (109.66 min). The two stores held the same data, so the seeded networks repeat across
  runs and stores.
- **Figures.** Drawn from the scratch run, the LSTM loss curve follows the published one
  (about 1.29 falling to about 0.68) with a smoother validation loss, and the 24-hour
  prediction window differs from the published one only by an hour at a few edges. The
  published LSTM figures came from an unseeded run, so they are not expected to match.

## Stage 09: multivariate LSTM (2026-10-04)

On 2026-10-04 a ninth stage was added: the published LSTM, reading three weather covariates
beside the class codes. It is not in the paper. Three design proposals were written and
judged, and the judged design was implemented with the departures listed below. The
proposals, the judgement, the design-time screens and the check script
(`verify_stage09.py`) ran from that session's scratch folder and are not archived; what
remains in the repository is the test suite.

### What was added

- **`src/helpers/analysis/weather_covariates.py`** (new): `COVARIATES`, `CovariateScale`,
  `MultivariateDataset`, `build_multivariate_dataset`, `training_window_hours` and
  `covariate_channels`.
- **`neural_networks.py`:** `build_multivariate_lstm`, built with the functional API with
  inputs named `class_codes` and `covariates`, `train_multivariate_network` and
  `predict_multivariate_probabilities`. The body of `train_network` moved into `_fit`, which
  both training functions call; its only edit is that the training and validation inputs
  became parameters.
- **`stages.py`:** `MULTIVARIATE_LSTM_FOLDER`, `prepare_multivariate_dataset`,
  `multivariate_dataset_tables` and `train_multivariate_lstm`. The tail of `_fit_and_score`
  moved unchanged into `_scored`, which stages 06, 07 and 09 call.
- **`workflow.run_study`:** the stage-09 block after the forest, and the summary key
  `multivariate_lstm`.
- **Configuration:** `analysis.forecasting.multivariate_lstm: {enabled: true}` in
  `config.yaml` and `MultivariateLstmConfig` in `config.py`.
- **Tests:** the suite grew from 434 to 466 tests, in `tests/test_stages.py`,
  `tests/test_workflow_api.py` and `tests/test_config.py`.
- **Outputs:** `09_multivariate_lstm/` with tables 01–04 named as in `06_lstm`,
  `05_covariate_scaling.csv`, `06_imputed_covariates.csv`, `07_hourly_covariates.csv` and
  `model.keras`; [pipeline.md](pipeline.md) describes them.

The formulas are in [theoretical_background.md](theoretical_background.md), Section 7, and
the evidence for the variables in Section 9.

### Design decisions and why

- **Variables: temperature, relative humidity and station pressure.** None of the three is
  missing in any hour a validation or test window reads. The others are left out:
  - dew point is fixed by temperature and relative humidity, and is missing in the same
    2,992 hours;
  - humidex and wind chill are ECCC indices of temperature, dew point and wind, reported only
    in warm or in cold hours;
  - visibility is never reported;
  - wind speed is missing in 97 hours the test windows read but in only 21 hours the training
    windows read, too few to teach its missing-value flag, and a design-time screen inside
    the training windows found no gain from wind beyond the three kept;
  - precipitation in millimetres is left out, so that the weather is the only difference
    from the published LSTM.

  Stage 03's correlations were not used to choose, because they include the test period.
  The set is a module constant, not a setting: it defines the model as `LSTM_UNITS` does,
  and a list setting would need rules for which variables are allowed.
- **Missing values: the training mean and a flag.** A missing value becomes 0 after
  standardising, and a flag channel per covariate marks it.
  - Every window the other classifiers read is kept, so all four score the same 8,759 test
    windows.
  - No later value fills an earlier one.
  - Gaps of up to 1,926 consecutive analysed hours (relative humidity, 2018) rule out
    filling forwards or interpolating.
  - The flag lets the network discount the 5,753 training windows that read a filled value.
    On the shipped record no validation or test window reads one.
- **Scaling on the hours the training windows read.** Each covariate's mean and population
  standard deviation (ddof 0, as scikit-learn's `StandardScaler`) are taken over its
  observed values in the first `n_train + L − 1` = 70,097 analysed hours. So no validation or
  test target, and no hour that only validation or test windows read, shapes the scaling. One
  proposal also included the next hour, the last training target, which is equally free of
  leakage; the statistics of the inputs are taken over the inputs instead. With about 70,000
  hours, ddof 1 would change the standard deviations by less than 1e-5 relative.
- **The LSTM's training settings.** The configuration section holds `enabled` and nothing
  else. Stage 09 trains with `lstm.epochs` and `lstm.batch_size`, even when the LSTM itself
  is disabled, so both LSTMs train on the same schedule and no setting is repeated.
  `multivariate_lstm.epochs` is refused as an unknown key.
- **The covariates join at the input.** They are concatenated with the embedded code, so
  every later layer is the published one, and the published LSTM is the special case of zero
  covariate weights. The model has 32,008 parameters (published LSTM: 30,808). The inputs are
  named because Keras matches the arrays it is given to inputs by name.
- **The hourly covariates are saved** (`07_hourly_covariates.csv`), as the hourly
  precipitation is in stage 01, so the saved model's inputs can be rebuilt from the run
  folder alone.
- **Stage 09 ships enabled.** It is expected to take the run from about 114 to about 215 min
  on the development Mac. [../paper/REPRODUCE.md](../paper/REPRODUCE.md#regenerating-from-a-new-run)
  says how to turn it off for the paper's 2-hour run.
- **Runs saved before stage 09 are refused, by decision.** `completed_run_settings`
  re-validates a run's saved settings against the strict schema, which now requires
  `analysis.forecasting.multivariate_lstm`. Every earlier run, the official full run
  `Extreme rainfall forecasting -- 20261003_234741 -- 7091` included, is refused with
  "analysis.forecasting.multivariate_lstm Field required" by `verify_paper.py`,
  `paper_figures.py` and the notebook. The schema was not loosened, and no old provenance
  file was edited. That run's verification stands as recorded in
  [Official full run against the live store](#official-full-run-against-the-live-store). The
  scripts of commit `acb8daf`, the last commit before stage 09, still read it: on 2026-10-04,
  extracted with `git archive` to a scratch folder, `verify_paper.py` printed ALL PASS on its
  22 claims. REPRODUCE.md gives the commands.

**Departures from the judged design.**
1. `weather_covariates.training_window_hours` computes `n_train + L − 1` once, for both the
   scaling and the stage-09 log line.
2. `_fit` takes `NetworkInputs`, one array or one array per input name, since it trains both
   kinds of network.
3. `_scored` sits in the section shared by the classifier stages, because stages 06, 07 and
   09 call it.
4. In `config.yaml` the comment on `multivariate_lstm` is on the two lines above it, to keep
   lines near 100 characters. It says that the stage trains with the LSTM's settings even
   when the LSTM is disabled.
5. `test_the_multivariate_lstm_trains_with_the_lstm_schedule` makes its own run, with the
   LSTM disabled and its settings at 2 epochs and batch size 128, because in the shared test
   run the LSTM and the CNN have the same 1-epoch schedule.
6. Two tests beyond the design: the imputed-window counts are recounted by hand, and the
   architecture test also compares the embedding layer's configuration.

Items 7–11 came from the review of the implementation:

7. A covariate is refused when it has fewer than two distinct observed values in the hours
   the training windows read, not when its standard deviation fails `std > 0`: a constant
   whose floating-point mean is inexact (101.3 kPa, say) has a standard deviation of about
   1e-14, which the design's check accepted. `CovariateScale` keeps the design's check
   (`test_a_scale_that_cannot_standardise_is_refused`), and the refusal test gained the
   101.3 case.
8. `MultivariateDataset(classes, hourly)` derives its `scales` at construction instead of
   taking them as an argument, so they cannot disagree with its hours;
   `build_multivariate_dataset` only selects the covariate columns.
   `test_a_covariate_window_never_reads_its_target_hour` therefore changes the first test
   target hour, which no training window reads, through `build_multivariate_dataset`.
9. `MultivariateDataset` also checks that the hours run in time order. The class windows
   keep no time of the first L hours, which the design's check skipped; this at least puts
   them before the first target. The mismatched-hours test gained that case.
10. Table 06 counts the windows that read a missing hour with
    `MultivariateDataset.windows_with_imputed_hours`, from the missing hours themselves,
    instead of slicing the flag channels in `stages.py`, so the channel layout stays in
    `weather_covariates.py`. The counts are the same.
11. The notebook's `save` helper now also displays each figure and closes it, so the
    figures of a run no longer accumulate in memory. The notebook is saved with its outputs
    cleared, as before; the outputs drawn from run `20261003_234741 -- 7091` that commit
    `3d769cb` carried are therefore gone from the working tree (git history keeps them), and
    the current notebook cannot read that run: runs saved before stage 09 are refused (see
    [Design decisions and why](#design-decisions-and-why)).

### Verification that stages 01–08 are unchanged

- **The moved code.** Before the edit, the 1-epoch probabilities and histories of
  `train_lstm` and `train_cnn` on the synthetic record were saved. After it, both are equal
  (`np.array_equal`, `assert_frame_equal`), and the saved set repeated exactly in a second
  process.
- **The real record, before and after.** Two runs against the live store, each with the
  shipped configuration except 2 epochs for the LSTM and the CNN and a scratch results
  folder:
  - before: commit `acb8daf` on a clean tree, run `… -- 20261004_134905 -- 42a0`;
  - after: the stage-09 working tree with the review's changes (departures 7–10), run
    `… -- 20261004_143842 -- 95f9`. Every CSV file it wrote, stage 09's included, is
    byte-identical to the first after run's, `… -- 20261004_140045 -- 6298`, made before
    those changes.

  Both completed and read the same snapshots as the official run: climate-hourly
  `snap_79a496ff…`, HLY01 `snap_07ef2a40…` and the inventory `snap_a044db04…`. Between them:
  - all 25 CSV files under `01_` to `08_` are byte-identical (`cmp`);
  - the summary sections `input_record` to `random_forest` are equal;
  - the 06 and 07 weights are equal (`get_weights`, 9 and 8 arrays; the `.keras` files hold
    their save time, so their bytes are not compared), and the 08 `model.joblib` bytes are
    equal;
  - the hashed sources differ only in the five intended modules: `neural_networks.py`,
    `weather_covariates.py`, `config.py`, `stages.py` and `workflow.py`;
  - `verify_paper.py` on the after run passes 22 of 22 claims.
- **The official run.** Its hashed sources equal the tree before the change.
- **In the suite.** `test_the_multivariate_lstm_leaves_every_earlier_output_unchanged` makes
  the same comparison on the synthetic record, between runs with stage 09 enabled and
  disabled.
- **Tooling.** `ruff format --check .` and `ruff check .` are clean. `python -m pytest`, with
  warnings as errors, gives 466 passed in about 90 s (434 in about 48 s before).

Intended differences: the `09_multivariate_lstm/` folder, the summary key
`multivariate_lstm`, the parameter `multivariate_lstm.enabled`, the new log lines, the new
source hashes and the longer run.

**Stage 09 in the 2-epoch after run.**
- The folder holds tables 01–07 and `model.keras`. Table 02's `time` and `actual` columns
  equal 06's row for row (8,759 rows), and table 07 holds the 87,615 analysed hours.
- The scaling equals the design's values: temperature 9.104637 / 10.837995 °C over 70,007
  hours, relative humidity 73.198197 / 17.445174 % over 67,105, station pressure
  100.382280 / 0.757588 kPa over 70,076 (mean / standard deviation / observed hours).
- Training windows that read a filled value: 922 (temperature), 4,984 (relative humidity),
  83 (station pressure); validation and test: none.
- The model has 32,008 parameters, with inputs `class_codes` and `covariates`.
- The saved model, with its inputs rebuilt from the run folder alone, reproduces the saved
  probabilities exactly, and the rebuilt scaling equals table 05.
- The log has the four new lines: the standardisation, the training settings, the test
  scores and the saved model.
- After 2 epochs, test accuracy 0.8608 and macro F1 0.3658 (the LSTM in the same run: 0.8846
  and 0.3234); recall 0.905 No-Rainfall, 0.339 1 sigma, 0.370 2 sigma, 0.686 3 sigma. This is
  a smoke test, not a result.
- Both LSTMs took 29 to 34 s per epoch.

### Not done yet

- **No full 200-epoch run with stage 09.** There is no stage-09 result yet, and the run time
  of about 3.6 hours is an estimate. After that run, stages 01–08 are to be compared with the
  official run as above (`cmp` of every CSV, the summary sections, the 06 and 07 weights, the
  08 `model.joblib` bytes), and `verify_paper.py` and `paper_figures.py` run on it.
- **One seed.** Each LSTM is trained once, with seed 42, and their initial weights differ.
  The test split has 27 2-sigma and 35 3-sigma windows, so one window moves those recalls by
  3.7 and 2.9 points. Several seeds per model, and paired tests on the shared test windows
  (McNemar counts, whose p-values the overlapping windows make optimistic), are follow-ups.
- **The variable choice rests on one station's record.** Wind is specified as a vector but
  not implemented (theoretical_background.md, Section 9).

## Publication clean-up (2026-12-23)

The paper is published, so this pass changed no result or claim.

**The figures in `paper/figures/` are now the published ones.** The folder held the LSTM figures
of a run of 2025-06-08, which earlier sections of this page call published. Comparison with the
paper's PDF on IEEE Xplore showed another run:
- The published loss, precision and recall curves equal, point for point, the PDFs drawn on
  2025-05-20 and committed at `1315814`. Those files are back in the folder.
- The published testing figure is a PNG image that was never in the repository. It is now
  `LSTM_Testing.png`, pixel for pixel.
- The two rainfall figures show the published data; the paper's copies differ in text size and
  proportions.

No tracked run holds the published curves, so no table of that run exists. The run of 2025-06-08
is MLflow run `ac371d2bfaa848dab3d92745d7612354` at commit `4714f14`. Its history, confusion
matrix, testing window and four figures are in `paper/lstm_run_2025-06-08/`, and
`tests/test_archived_lstm_run.py` checks that the tables draw the figures exactly.

**Code.**
- Every signature has type hints and every public class and function a docstring; `ruff.toml`
  now checks both (`ANN`, `D`), and `mypy.ini` checks that the hints are right.
- The run records are written beside their final name and moved into place. Before, a run
  stopped while writing `00_run_metadata.yaml` could leave a readable half with the status
  `completed`.
- `data/inputs/ploting.mplstyle` is now `plotting.mplstyle`. Its callers were the notebook, the
  README and `doc/pipeline.md`.
- `.gitignore` lists only what this project produces.

**Documents.** The README and `paper/REPRODUCE.md` described both repositories as unpublished;
both are on GitHub, and the installation steps now say so. The dated log of the author's own
store commands left REPRODUCE.md; it remains in [Live store, 2026-09-28](#live-store-2026-09-28).
`CITATION.cff` is new, and `tests/test_documents.py` checks the links between the documents.

**Verification** (Linux, the pinned packages, the database's `main` at `00ace3f`): the previous
code run twice and the new code run once on the synthetic record, with 3 epochs for the LSTM and
the CNN, gave byte-identical CSV files for all nine stages, equal summaries, equal weights of the
three networks and an equal forest file.

**Not done.** No run on the real record: the store is on the author's machine. The code that
computes results was not edited, apart from the check of a missing UTC offset in
`_standard_utc_offset`, which no IANA timezone triggers.

## What was not done

- **One seed only.** Both full runs use seed 42. How much the network scores vary with the
  seed is not measured.
- **Stage 09 has had no full run;** see
  [Stage 09: not done yet](#not-done-yet).
- **The HLY01 timing defect is documented but not corrected** in the store. When it is
  corrected, set `PRECIPITATION_DELAY` to zero; until then the agreement check refuses a moved
  clock.
- **The test suite came late.** The validation above was done with session scripts, not with
  the repository's tests. Apart from `tests/test_scripts.py`, the suite in `tests/` was
  written at the same time as the first version of this documentation, against a fake
  store. Its results are under the final reviews above.
- **The paper figures in `paper/figures/` were not regenerated** from a new run.
