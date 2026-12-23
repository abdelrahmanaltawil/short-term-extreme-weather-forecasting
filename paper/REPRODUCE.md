# Reproducing the paper

The paper is A. Altawil, S. Hassini and E. Hassini, "A Framework for Short-Term Forecasting
of Extreme Weather Events", 2025 IEEE 9th Forum on Research and Technologies for Society and
Industry (RTSI), pp. 238-243, doi: 10.1109/RTSI64020.2025.11212227. Its data-dependent
numbers come from the hourly record of ECCC station HAMILTON RBG CS (Climate ID 6153301). Its
six data figures are in `paper/figures/`. Two scripts check the numbers and redraw the figures
from a completed workflow run:
- `scripts/verify_paper.py`;
- `scripts/paper_figures.py`.

Stage 09, the multivariate LSTM, is not in the paper. It touches no claim and no figure, and
the shipped configuration trains it; [Regenerating from a new run](#regenerating-from-a-new-run)
says how to leave it out.

## Archived outputs

**The published figures** are in `figures/`, unchanged since the paper. They are never
regenerated in place:
- `Rainfall_Frequency_Distribution.pdf`, `Rainfall_Sigma_Classes.pdf`;
- `LSTM_Loss.pdf`, `LSTM_Precision.pdf`, `LSTM_Recall.pdf`, `LSTM_Testing.pdf`;
- `framework.png`, the framework diagram.

**The published LSTM run** is in [published_lstm_run/](published_lstm_run/README.md): its
training history, its confusion matrix on the test windows and the 24 predictions of the
testing figure. The training was not seeded and the trained model was not kept, so the run
cannot be repeated, but these files draw the four published LSTM figures exactly
(`tests/test_published_lstm_run.py`).

## Environment

Python 3.12 with the versions pinned in `requirements.txt`, LaTeX, and the database repository
beside this one. Install as the README's [Installation](../README.md#installation) section says.

## The research data store

The workflow reads `../database/ResearchDataStore`. That store is local to a machine, and Git
does not carry it. For Climate ID 6153301 it must hold three datasets. The snapshots are those
the validated full run read:

| Dataset | Used for | Snapshot |
|---|---|---|
| `eccc_station_inventory` | the station's timezone (America/Toronto) | `snap_a044db0435784c3fa1adde9467d25bb3` |
| `eccc_hly01_observations` | precipitation | `snap_07ef2a40d5de49f88031d65d80332550` |
| `eccc_climate_hourly_observations` | every other weather variable | `snap_79a496ff47a1448da3a09bbda6a7ce94` |

There are two ways to get a store:
- **Copy the author's.** Put the whole `ResearchDataStore/` folder in the database repository
  root (44 GB on 2026-10-03, other datasets included), then run `$RS doctor --verify-all` as
  below. Only a copy is sure to give the author's record.
- **Build one.** Ingest the inventory and HLY01 with the database repository's runbook
  (`docs/runbook.md`), then fetch and ingest climate-hourly as below.

Run every store command in the database repository root, with this project's environment and no
other process using the store:

```bash
cd ../database  # from this repository's root
unset RESEARCH_DATA_ROOT  # the commands then use ResearchDataStore/ there
RS=../short-term-extreme-weather-forecasting/.venv/bin/research-store
$RS fetch eccc_climate_hourly_observations \
  --station 6153301 --start 2000-01-01 --end 2026-09-01
# prints the absolute path of the manifest it wrote, ending in
# ResearchDataStore/downloads/eccc_climate_hourly_observations/<manifest>.tsv
$RS ingest eccc_climate_hourly_observations \
  ResearchDataStore/downloads/eccc_climate_hourly_observations/<manifest>.tsv \
  --publisher-vintage 'MSC GeoMet climate-hourly (pygeoapi 0.20.0), retrieved <YYYY-MM-DD>'
$RS doctor --verify-all
```

- **`fetch`** is the only step that uses the network: 27 yearly windows, 54 requests.
- **`ingest`** prints the new snapshot ID. Repeating it with the same manifest adds nothing and
  prints the same ID.
- **`doctor --verify-all`** re-hashes every fragment in the store, so it is slow. It must exit 0
  with no failed, missing or unreferenced fragment.

**A later fetch can differ.** It returns ECCC's current values, and ECCC revises them. The
author's fetch of 2026-09-25 gave 225,689 rows in 52 fragments with 0 rejections; the database's
ingestion report (`docs/ingestion-reports/2026-09-25-eccc-climate-hourly.md`) lists the other
values to compare. Every run records the snapshot IDs it read in `00_run_metadata.yaml`
(`data_sources`).

**When the workflow refuses the store.** It stops before creating a run folder, rather than
guess, when:
- the installed `research_store` does not declare a dataset or variable (`KeyError`: the
  database checkout is too old);
- the store holds nothing of a dataset for the station and period (`ValueError`): it is not
  ingested, or the period lies outside its record;
- a dataset has no observed value in the period;
- a variable is stored in another unit;
- the HLY01 and climate-hourly precipitation differ in an hour both observed.

**What the last check misses.** It compares only the hours where both datasets have a value.
There it catches a clock that moved and a value that one dataset revised to another value. A
value revised to missing, a revision in an hour only HLY01 observed, and the same revision made
in both datasets all pass it; only `verify_paper.py` notices those, as a change in a published
number.

**HLY01's clock.** The store files HLY01 one hour late, a defect its registry documents, and
`preprocessing.PRECIPITATION_DELAY` (1 h) compensates. When the store corrects HLY01, set that
constant to zero.

## Regenerating from a new run

Run from the repository root:

```bash
python src/workflow.py
PAPER_RUN="data/results/<run folder>" python scripts/verify_paper.py
PAPER_RUN="data/results/<run folder>" python scripts/paper_figures.py
```

1. **The workflow** runs every stage with `data/inputs/config/config.yaml`. The shipped
   values are the published ones: the period [2013-12-10 16:00, 2025-03-07 00:00) LST,
   multiplier 29, 32-hour windows, 20 % held out, seed 42, LSTM 200 epochs of batch 25, CNN
   200 epochs of batch 100, and a forest of 100 trees. It saves one run folder under
   `data/results/`.
   - **Stage 09 is enabled as shipped.** It trains the multivariate LSTM with the LSTM's 200
     epochs of batch 25, which is expected to add about 1.7 h: no full run with it has been
     made yet. For the paper alone, set it off under `analysis.forecasting` in
     `data/inputs/config/config.yaml` before running:

     ```yaml
     multivariate_lstm: {enabled: false}
     ```

     Stages 01–08 do not depend on it: a 2-epoch run with it enabled wrote the same bytes in
     every stage 01–08 table as the code before it was added (see
     [migration.md](../doc/migration.md#stage-09-multivariate-lstm-2026-10-04)).
   - Without stage 09 the run takes about 2 hours on an Apple M1 Max, almost all of it the
     LSTM: the two full runs, made before stage 09 was added, took 109.66 and 114.16 min.
   - `TF_CPP_MIN_LOG_LEVEL=3` hides TensorFlow's harmless C++ log lines.
2. **`verify_paper.py`** prints one `[PASS]`/`[FAIL]` line per claim. It exits with status 1
   if any claim fails, and it refuses a run that did not complete. A run without the random
   forest skips the forest's claims and still checks the paper's. All 22 claims (table below)
   passed on the validated full run of 2026-10-03; see
   [migration.md](../doc/migration.md#official-full-run-against-the-live-store).
3. **`paper_figures.py`** redraws the six figures into `paper/figures/`, overwriting the
   published files. Run it only for a deliberate revision, or compare and restore
   afterwards:

   ```bash
   git diff --stat paper/figures
   git checkout -- paper/figures
   ```

   It renders all six figures before writing any, so a missing table or a LaTeX error
   leaves the folder untouched. It refuses a run that did not train the LSTM, which four of
   the figures show.

Neither script re-trains or recomputes. Both read the run's status from
`00_run_metadata.yaml`, its settings from `00_experiment_parameters.yaml`, and its stage
tables and `00_run_summary.yaml`.

**Runs saved before stage 09 are refused,** because the scripts validate a run's saved settings
against the current schema. That includes the validated full run
`Extreme rainfall forecasting -- 20261003_234741 -- 7091`. To check such a run again, use the
scripts of the tag `paper-run-7091`, the last commit before stage 09, from any empty folder
outside the repository:

```bash
mkdir -p ../paper-run-7091
git archive paper-run-7091 src scripts | tar -x -C ../paper-run-7091
PAPER_RUN="data/results/Extreme rainfall forecasting -- 20261003_234741 -- 7091" \
  .venv/bin/python ../paper-run-7091/scripts/verify_paper.py
```

## Claims checked

| Claim | Published value | Run source |
|---|---|---|
| Observed precipitation hours | 87617 | summary `input_record.observed_hours` |
| Wet hours before cleaning: count, mean, std, maximum | 7132; 1.207249; 2.067983; 48.800000 mm | `02_record_statistics/02_descriptive_statistics.csv` (`raw_wet_hours`) |
| Outlier bound | 33.2 mm | summary `input_record.outlier_bound_mm` |
| Outliers removed | 2 | summary `input_record.removed_outliers` |
| Class proportions: No-Rainfall, 1, 2, 3 sigma | 0.918621, 0.074736, 0.003630, 0.003013 | `04_sigma_classification/03_class_frequency.csv` |
| ADF p-value, all cleaned hours | 0.0 | `02_record_statistics/01_stationarity.csv` |
| ADF p-value, cleaned wet hours | 2.076349431611963e-14, within a relative 1e-6 | same |
| Random forest, not in the paper: accuracy; recall and support per class | 0.8962; 0.38/641, 0.26/27, 0.06/35, 0.94/8056 for 1, 2, 3 sigma and No-Rainfall | `08_random_forest/04_classification_report.csv`, summary |

The first 13 claims are the numbers the paper's notebook printed. The ADF p-value's last
digits depend on the statsmodels release, hence the tolerance. The random-forest claims come
from the multivariate project's notebook; a run with the forest disabled skips them.

## Figures and their data

| Figure | Run data |
|---|---|
| `Rainfall_Frequency_Distribution.pdf` | `04_sigma_classification/03_class_frequency.csv`; bars in descending proportion, the 2 and 3 sigma values labelled |
| `Rainfall_Sigma_Classes.pdf` | `01_input_record/01_hourly_precipitation.csv` joined with `04_sigma_classification/02_hourly_classes.csv`, year 2018; the wet-hour mean and the first two limits from the summary |
| `LSTM_Loss.pdf`, `LSTM_Precision.pdf`, `LSTM_Recall.pdf` | `06_lstm/01_training_history.csv` |
| `LSTM_Testing.pdf` | `06_lstm/02_test_predictions.csv`: 24 consecutive test windows from index 6178, which starts at 2024-11-19 11:00 LST with the published split |

## What reproduces bit for bit, and what does not

- **Exactly.** These were checked against the original code run on the original files,
  with a scratch copy of the store built from the same fetch:
  - the record counts, the outlier bound and the removed outliers;
  - the sigma limits, the hourly classes and their proportions;
  - both ADF tests and the descriptive statistics;
  - the windows and splits, and the class weights;
  - the random forest's predictions and report.

  Redrawn from such a run, `Rainfall_Frequency_Distribution.pdf` and
  `Rainfall_Sigma_Classes.pdf` equal the published PDFs in every PDF object except the
  document-information block, which names Matplotlib 3.10.8 instead of 3.10.3 and has no
  creation date.
- **Run to run, but not against the paper:** the LSTM and CNN.
  - They are seeded (`random_state`) with TensorFlow op determinism, so a rerun gives
    bit-identical weights, histories and predictions. That needs the pinned TensorFlow,
    Keras and NumPy, whose versions each run records.
  - This was verified with 2-epoch runs on the development Mac only; other hardware was not
    checked.
- **Archived, but not reproducible by a new run:** the published LSTM figures.
  - They came from an unseeded 200-epoch run, whose record is in
    [published_lstm_run/](published_lstm_run/README.md) and draws them exactly.
  - A new run's loss, precision, recall and testing figures have the published styling but
    different curves.
  - `verify_paper.py` checks no LSTM score, because a new run cannot repeat them.
  - The CNN's only recorded run in the multivariate notebook trained for 3 epochs.
- **Not in the paper:** stage 09, the multivariate LSTM. It is seeded like the other
  networks. The test suite trains it twice with the same seed on the synthetic record and
  checks that the probabilities and histories are bit-identical; a repeat on the real record
  has not been checked. It has not been run for 200 epochs.
- **Not a paper number, but different from the original R output:** the Spearman
  correlations. They differ from R's in the 20 cells that involve a wind variable, by at most
  0.005444, because ECCC's climate-hourly service reports different wind values from the bulk
  files in 44 wet hours: light winds in 39 hours of 2018, and a wind direction where the
  bulk files had none in 5 hours of October 2024 whose speed is missing in both. The six
  strong pairs are the same. See `doc/migration.md`.
- **Tied to the store's contents.** The climate-hourly data are live and ECCC revises them. A
  later ingest can change the weather variables, which the metadata's snapshot IDs will show.
  A precipitation value that one dataset revises to another value, in an hour both
  observe, stops the run through the agreement check. A value revised to missing, an HLY01
  revision in an hour climate-hourly lacks, or the same revision in both does not stop it;
  only `verify_paper.py` shows it.

## Tests

```bash
python -m pytest
```

The suite never opens the live store; it serves synthetic data through a fake one. For the
paper, `tests/test_scripts.py` runs both scripts on a hand-built completed run that holds the
published numbers, and holds that run to the file, column and summary layout of a run the
workflow wrote from the synthetic record. It checks that `verify_paper.py` passes, fails and
skips the forest correctly and reads every claim from a workflow-written run, and that
`paper_figures.py` writes all six figures or none. The figure test is skipped when LaTeX is
missing.
