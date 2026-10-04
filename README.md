# 3Sigma-STR: Short-Term Forecasting of Extreme Rainfall

This repository holds the numerical study behind the 3Sigma-STR framework for forecasting
hourly rainfall intensity in the short term. It uses the hourly record of the Environment and
Climate Change Canada (ECCC) station HAMILTON RBG CS (Climate ID 6153301). The framework has
three steps:

1. Each observed hour is placed in one of four classes by the "3-sigma" limits of the wet
   hours: No-Rainfall, 1 sigma (low), 2 sigma (moderate) or 3 sigma (extreme).
2. The hourly classes are read as a sequence.
3. An LSTM network predicts the class of the next hour from the 32 hours before it.

![The 3Sigma-STR framework](paper/figures/framework.png)

The framework was published at IEEE RTSI 2025:

> A. Altawil, S. Hassini and E. Hassini, "A Framework for Short-Term Forecasting of Extreme
> Weather Events," 2025 IEEE 9th Forum on Research and Technologies for Society and Industry
> (RTSI), Tunis, Tunisia, 2025, pp. 238-243, doi: 10.1109/RTSI64020.2025.11212227.

The repository also includes the work of the companion project
[multivariate-extreme-weather-forecasting](https://github.com/abdelrahmanaltawil/multivariate-extreme-weather-forecasting),
which extended the framework. From that project it adds:
- a 1-D CNN and a random forest, trained on the same class sequences as the LSTM;
- a Spearman rank-dependence analysis of the station's weather variables during wet hours,
  ported from R.

This repository adds one extension of its own: a multivariate LSTM (stage 09) reading
temperature, relative humidity and station pressure beside the classes.

None of these extensions is in the paper. The software design follows
[algorithm-template](https://github.com/abdelrahmanaltawil/algorithm-template).
[doc/migration.md](doc/migration.md) records how the two original repositories were merged
and how the results were checked against the original code.

## What the pipeline does

- **Reads the record** of the configured period from the research data store:
  - precipitation from ECCC's HLY01 archive, checked against climate-hourly's own in every
    hour both observed;
  - every other weather variable from ECCC's climate-hourly observations;
  - the station's timezone from the station inventory.
- **Cleans the record.** Hours without precipitation are dropped, and wet hours above
  Q3 + 29 IQR (33.2 mm) are removed as outliers.
- **Tests stationarity.** It runs augmented Dickey-Fuller tests on the cleaned series and on
  its wet hours, and computes descriptive statistics before and after cleaning.
- **Correlates the weather variables** with Spearman rank correlations over the wet hours,
  pair by pair on the hours where both variables were observed, and reports the pairs above
  0.4.
- **Classifies every hour** by the sigma limits mean + k × std of the wet hours, k = 1, 2, 3.
- **Builds the forecasting dataset:** 32-hour windows of classes and the class that follows
  each, split in time order into training, validation and test windows, with class weights
  that balance the training targets.
- **Trains the classifiers:** the published LSTM, the CNN and the random forest, each scored
  on the test windows. The networks are seeded, so a run repeats bit for bit with the pinned
  package versions; this was checked on the development Mac only.
- **Trains the multivariate LSTM (stage 09, not in the paper):** the published LSTM, reading
  at every hour of the window the standardised temperature, relative humidity and station
  pressure beside the class, with a flag for each missing value. It trains with the LSTM's
  epochs and batch size and is scored on the same test windows.

## Data

The data are ECCC's:
- **HLY01 hourly archive** (`eccc_hly01_observations`): hourly precipitation. It equals the
  published record in every hour the paper observed.
- **MSC GeoMet `climate-hourly`** (`eccc_climate_hourly_observations`): temperature, dew
  point, relative humidity, wind direction and speed, visibility, station pressure, humidex
  and wind chill. Its precipitation is read only to check HLY01's.
- **Station inventory** (`eccc_station_inventory`): the station's timezone.

The project reads all three through the
[research data store](https://github.com/abdelrahmanaltawil/database), which archives every
source file; each run's metadata records the store snapshots it read. The three dataset names
are constants in `src/preprocessing.py`, not settings, because the loader is written for
exactly these datasets. This repository contains no data files.

**Data Source: Environment and Climate Change Canada.** The climate-hourly observations are
published under the Environment and Climate Change Canada Data Services End-use Licence,
version 2.1.1, which requires that attribution and supplies the data "as is". The database
repository documents each dataset's source and terms.

## Installation

The readers use the `research_store` package and the datasets of the sibling
[database](https://github.com/abdelrahmanaltawil/database) repository. Keep both
repositories under the same parent directory; `requirements.txt` installs that sibling in
editable mode (`-e ../database`).

**Status on 2026-10-04: both repositories are committed locally, but nothing on GitHub can
run the pipeline yet.**
- **This repository.** The restructured code is committed on the local branch
  `restructure/algorithm-template`, which is not pushed. GitHub has only `main` (`5fe87ef`),
  which holds the original notebook.
- **The database repository.** The loader calls `research_store.describe`, which is in
  commit `4229b00`, the head of the database's `audit-fixes-2026-08-31` branch, and not on
  its `main`. It also needs the `eccc_climate_hourly_observations` dataset and its ingester.
  Those are commit `979d171` on the local branch `feature/eccc-climate-hourly`, which
  starts at `4229b00` and is not pushed.

**Today, only the author's machine can install it,** with both checkouts side by side.
From this repository's root:

```bash
git -C ../database status --short --branch  # first line: ## feature/eccc-climate-hourly
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python -c "import research_store; research_store.describe('eccc_climate_hourly_observations')"
```

The last command checks the installed `research_store`: it raises `AttributeError` on a
checkout without `describe` (the database's `main`) and `KeyError` on one that does not
declare the dataset.

**For a fresh clone to work, the author must publish both:**
1. In the database repository, push `feature/eccc-climate-hourly`
   (`git push -u origin feature/eccc-climate-hourly`), or merge it into `main` and push that.
2. In this repository, push `restructure/algorithm-template`, or merge it into `main` and
   push that.

Then a new machine installs with:

```bash
git clone https://github.com/abdelrahmanaltawil/database.git database
git -C database checkout feature/eccc-climate-hourly  # skip if the work was merged into main
git clone https://github.com/abdelrahmanaltawil/short-term-extreme-weather-forecasting.git
cd short-term-extreme-weather-forecasting
git checkout restructure/algorithm-template  # skip if the work was merged into main
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

What each part needs:
- **Python 3.12.** `requirements.txt` pins TensorFlow, Keras, NumPy, scikit-learn, pandas and
  the rest exactly. The seeded networks repeat bit for bit only with those versions.
- **LaTeX,** for the paper figures and the notebook's figures, which set `text.usetex`.
- **The data store.** It lives in `../database/ResearchDataStore/`. It is local and is not
  cloned with the repository. The store must hold the three datasets above for Climate ID
  6153301.
  - **The author's store holds all three.** `eccc_climate_hourly_observations` was ingested
    on 2026-09-28 as snapshot `snap_79a496ff47a1448da3a09bbda6a7ce94`.
  - **A new machine** must copy the author's store or build its own with the database
    repository's runbook. Building it includes fetching and ingesting climate-hourly. The
    store commands run in the database repository root, not in this one.
  - [paper/REPRODUCE.md](paper/REPRODUCE.md#prerequisite-the-research-data-store) gives the
    commands.

## Running it

```bash
python src/workflow.py  # settings come from data/inputs/config/config.yaml
```

Run it from the repository root, because relative paths in the configuration start at the
working directory. With the shipped configuration the run is expected to take about 3.6
hours on an Apple M1 Max, about 1.7 h of it the multivariate LSTM; set
`analysis.forecasting.multivariate_lstm.enabled: false` to skip it. That is an estimate: no
full run with stage 09 has been made yet. The recorded full run without stage 09 took 114
min, 101.5 of them the 200-epoch LSTM, and in a 2-epoch run the two LSTMs took about the
same time per epoch (29 to 34 s). It writes one folder:

```text
data/results/Extreme rainfall forecasting -- <YYYYmmdd_HHMMSS> -- <id>/
  00_run_logs.log  00_experiment_parameters.yaml  00_run_summary.yaml  00_run_metadata.yaml
  01_input_record/  02_record_statistics/  03_weather_dependence/  04_sigma_classification/
  05_sequence_dataset/  06_lstm/  07_cnn/  08_random_forest/  09_multivariate_lstm/
```

- **Stage folders.** Each numbered folder holds the CSV tables of one stage. The classifier
  folders also hold the trained model (`model.keras` or `model.joblib`).
- **Summary.** `00_run_summary.yaml` holds each stage's outcome scalars.
- **Metadata.** `00_run_metadata.yaml` records provenance (including the research store's
  version and commit), the three store snapshots read, and the final status: `completed`,
  `failed` or `interrupted`.
- **Failures.** If a stage fails, the tables of the stages that finished are still saved.
  Invalid settings, a store that does not hold a dataset for the period, and an unreadable
  or inconsistent store record stop the run before a folder is created.

**From Python.** `workflow.main(config_path)` runs a study and returns its folder. There are
no command-line options: to run another configuration, pass its path to `main`.
[doc/pipeline.md](doc/pipeline.md) maps the stages, their outputs and the settings that
steer them.

**Notebook.** [notebooks/analysis.ipynb](notebooks/analysis.ipynb) plots the newest
completed run, or the one named in its `RUN_DIR`, and saves each figure in the matching
stage folder. It never re-trains.

**Paper scripts.** Two scripts read a completed run named by `PAPER_RUN`:
- `scripts/verify_paper.py` checks the published numbers.
- `scripts/paper_figures.py` redraws the six paper figures.

See [paper/REPRODUCE.md](paper/REPRODUCE.md). Stage 09 touches no claim or figure. The
scripts and the notebook re-validate a run's saved settings, so they refuse a run saved
before stage 09 was added, whose settings lack `multivariate_lstm`; REPRODUCE.md says how to
re-check such a run.

## Project structure

```text
├── data/
│   ├── inputs/
│   │   ├── config/config.yaml       # the run file: store, station, period and every setting
│   │   └── ploting.mplstyle         # shared matplotlib style
│   └── results/                     # one folder per run (ignored)
├── doc/
│   ├── pipeline.md                  # modules, stages, outputs and configuration
│   ├── theoretical_background.md    # the 3-sigma transformation, the models and the formulas
│   ├── migration.md                 # repository history, data sources and validation records
│   ├── software_guidelines.md       # design rules and review checklist
│   └── original-project-readmes.md  # the two merged projects' READMEs, unchanged
├── notebooks/analysis.ipynb         # figures from a saved run
├── paper/
│   ├── REPRODUCE.md                 # reproducing the paper's numbers and figures
│   └── figures/                     # the published figures and the framework diagram
├── scripts/
│   ├── paper_figures.py             # the six paper figures, from a completed run
│   └── verify_paper.py              # the published numbers, checked against a completed run
├── src/
│   ├── workflow.py                  # run setup, the stage sequence and saving
│   ├── preprocessing.py             # the station record from the store, and its cleaning
│   ├── postprocessing.py            # tables, models, summary, parameters and metadata writers
│   └── helpers/
│       ├── stages.py                # scientific stages and their result records
│       ├── run_support.py           # run folders, logging, provenance, completed runs
│       ├── definitions/
│       │   ├── config.py            # validated, frozen settings
│       │   └── value_domain.py      # rainfall classes, weather variables, the hourly records
│       └── analysis/
│           ├── record_statistics.py     # ADF stationarity and descriptive statistics
│           ├── weather_dependence.py    # Spearman dependence on the wet hours
│           ├── sigma_classification.py  # sigma limits and class frequencies
│           ├── sequence_dataset.py      # windows, chronological split, class weights
│           ├── weather_covariates.py    # the multivariate LSTM's scaled covariates and flags
│           ├── neural_networks.py       # seeding, the three networks, training, prediction
│           ├── random_forest.py         # the class-balanced random forest
│           └── evaluation.py            # confusion matrix and classification report
├── tests/
├── AGENTS.md, CLAUDE.md             # instructions for coding assistants
├── pytest.ini, ruff.toml
└── requirements.txt

../database/
└── ResearchDataStore/               # the research data store (local, not in Git)
```

## Configuration

`data/inputs/config/config.yaml` has four roots: `data`, `preprocessing`, `analysis` and
`postprocessing`. Every field is required; nothing falls back to a default. The shipped
values reproduce the published framework, and also train stage 09, which is not in the
paper.

| Group | Contents |
|---|---|
| `data` | `store_path`, `climate_id` and `period.start`/`end` (local standard time). The datasets are not settings (see [Data](#data)) |
| `preprocessing` | `outlier_iqr_multiplier` (29.0) |
| `analysis.weather_dependence` | The `variables` to correlate and the `strong_correlation` threshold (0.4) |
| `analysis.forecasting` | `sequence_length` (32), `held_out_fraction` (0.2), `random_state` (42), and each classifier's `enabled` flag, `epochs` and `batch_size` (LSTM 200/25, CNN 200/100) or `n_estimators` (forest 100) |
| `analysis.forecasting.multivariate_lstm` | `enabled` only (shipped `true`). Stage 09 trains with the `lstm` section's `epochs` and `batch_size`, even when the LSTM itself is disabled |
| `postprocessing.save_path` | Results root |

Settings are validated once, when the file is loaded, by strict and frozen Pydantic models.
They reject:
- repeated or unknown keys, the removed `data.sources` and `data.raw_data_dir` among them;
- YAML booleans in numeric fields;
- a climate ID written as a number, or a period hour that YAML reads as a date or date-time
  rather than text (quote both, as in `"2013-12-10 16:00"`);
- an empty or `.` path;
- a period that is not on whole hours or does not end after it starts;
- fractions outside (0, 1);
- fewer than two variables to correlate, or a variable named twice.

The architecture sizes (LSTM units, filters, dropout rates) are constants in
`neural_networks.py`, because the original notebooks never exposed them. Stage 09's
covariates and their scaling rule are constants in `weather_covariates.py`, because they
define that model.
[doc/pipeline.md](doc/pipeline.md) lists every rule.

## Testing

```bash
python -m pytest
python -m ruff format --check .
python -m ruff check .
```

Warnings are treated as errors (`pytest.ini`). The suite has one module per part of the
pipeline, among them:
- the configuration schema;
- the value domain;
- the store loader and the cleaning;
- the stages, against hand computations and the scikit-learn, statsmodels and pandas
  references;
- the writers;
- the paper scripts.

It never opens the live store and never reaches the network. `tests/fake_store.py` serves
synthetic versions of the three datasets in the store's own schema, including HLY01's
one-hour-late clock, through `research_store.load`, with the real loader's signature and its
refusals of a dataset or period it does not hold.

The equivalence of the new pipeline with the original notebooks and the R script, on the real
record, was checked outside the suite. [doc/migration.md](doc/migration.md) lists those
checks and their results. For a change to the science, also follow
[paper/REPRODUCE.md](paper/REPRODUCE.md) and compare a full run before and after.

## Software guidelines

Follow [doc/software_guidelines.md](doc/software_guidelines.md) when changing or reviewing
code; section 11 is the review checklist. [AGENTS.md](AGENTS.md) and [CLAUDE.md](CLAUDE.md)
apply the same rules to coding assistants. The rules in short:
- keep the pipeline explicit in `src/workflow.py`;
- group code by its reason to change;
- convert store data into domain objects at the boundary (`preprocessing.py`);
- add abstractions only when they earn their place.

## License

MIT; see [LICENSE](LICENSE). The data remain ECCC's, under their own terms (see [Data](#data)).
