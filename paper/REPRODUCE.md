# Reproducing the paper

The paper is A. Altawil, S. Hassini and E. Hassini, "A Framework for Short-Term Forecasting
of Extreme Weather Events", 2025 IEEE 9th Forum on Research and Technologies for Society and
Industry (RTSI), pp. 238-243, doi: 10.1109/RTSI64020.2025.11212227. Its data-dependent
numbers come from the hourly record of ECCC station HAMILTON RBG CS (Climate ID 6153301). Its
six figures are in `paper/figures/`. Two scripts check the numbers and redraw the figures from
a completed workflow run:
- `scripts/verify_paper.py`;
- `scripts/paper_figures.py`.

Stage 09, the multivariate LSTM, is not in the paper. It touches no claim and no figure, and
the shipped configuration trains it; [Regenerating from a new run](#regenerating-from-a-new-run)
says how to leave it out.

## Archived outputs

These files are the published figures, moved here unchanged from the original `Results/` and
`Resources/` folders. They are never regenerated in place:
- `figures/Rainfall_Frequency_Distribution.pdf`, `figures/Rainfall_Sigma_Classes.pdf`;
- `figures/LSTM_Loss.pdf`, `figures/LSTM_Precision.pdf`, `figures/LSTM_Recall.pdf`,
  `figures/LSTM_Testing.pdf`;
- `figures/framework.png`, the framework diagram.

## Environment

- **Python 3.12** with the exact versions pinned in `requirements.txt`: TensorFlow 2.18.0,
  Keras 3.10.0, NumPy 2.0.2, scikit-learn 1.7.0, SciPy 1.15.2, statsmodels 0.14.6, pandas
  2.3.0 and matplotlib 3.10.8, among others.
- **LaTeX,** because the figures and the notebook set `text.usetex`.
- **The database repository** beside this one; `requirements.txt` installs its
  `research_store` package in editable mode.

Install as the README's [Installation](../README.md#installation) section says. On
2026-10-04 that works only on the author's machine, because neither repository has pushed
the code this study runs:
- this repository's restructure is committed on the local branch
  `restructure/algorithm-template`, which is not pushed;
- in the database repository, `eccc_climate_hourly_observations` is commit `979d171` on the
  local branch `feature/eccc-climate-hourly`, which starts at `4229b00`, the head of
  `origin/audit-fixes-2026-08-31`, and is not pushed.

The README lists what must be committed and pushed before a fresh clone can run the
workflow.

## Prerequisite: the research data store

The workflow reads `../database/ResearchDataStore`. That store is local to the machine, and
Git does not carry it. For Climate ID 6153301 it must hold:

| Dataset | Used for | In the author's live store |
|---|---|---|
| `eccc_station_inventory` | the station's timezone (America/Toronto) | snapshot `snap_a044db04…` |
| `eccc_hly01_observations` | precipitation | snapshot `snap_07ef2a40…` |
| `eccc_climate_hourly_observations` | every other weather variable | snapshot `snap_79a496ff…`, ingested 2026-09-28 |

**The author's store holds all three.** The author ingested `eccc_climate_hourly_observations`
on 2026-09-28 as snapshot `snap_79a496ff47a1448da3a09bbda6a7ce94`:
- 52 fragments and 225,689 rows, with 0 rejections;
- station 6153301 from 2000-08-17 17:00 to 2026-08-31 23:00 LST.

Its ingester version, registry hash and dataset digest equal those of the scratch rehearsal
(see [migration.md](../doc/migration.md#live-store-2026-09-28)). To check the store
read-only, start in this repository's root and change to the database repository, where
every store command runs:

```bash
cd ../database  # the database repository root: run every store command here
unset RESEARCH_DATA_ROOT
RS=../short-term-extreme-weather-forecasting/.venv/bin/research-store
$RS sql "SELECT snapshot_id, state, committed_at FROM catalog.main.snapshots
  WHERE dataset_id = 'eccc_climate_hourly_observations'"
$RS doctor
```

`sql` opens the catalogue read-only. `doctor` must exit 0 with no missing or unreferenced
fragment.

**A new machine has no store.** Its database checkout must be on `feature/eccc-climate-hourly`
(commit `979d171` or later; see [Environment](#environment)), which declares
`eccc_climate_hourly_observations` and its ingester. Without that dataset in its store, the
workflow stops before creating a run folder, with a `ValueError` that names the dataset and
points here. There are two ways to get a store:
- **Copy the author's.** Put the author's whole `ResearchDataStore/` folder in the database
  repository root. It held 44 GB on 2026-10-03, other datasets included. The catalogue's
  fragment paths are relative to the store root. Then run `$RS doctor --verify-all` in the
  database repository root, with `RS` set as above.
- **Build one.** Ingest the inventory and HLY01 with the database repository's runbook
  (`docs/runbook.md`), then fetch and ingest climate-hourly as below.

To build climate-hourly:
1. Work from the database repository root. The manifest path in the commands is relative to
   it: run from this repository, `ingest` fails with "No such file or directory".
2. Unset `RESEARCH_DATA_ROOT`, so the commands use `ResearchDataStore/` there.
3. Make sure no other process has the catalogue open.
4. Use an environment with `pytz`, such as this project's, whose `research-store` the
   commands below call. The database's `pyproject.toml` declares `pytz>=2024.1`, which
   DuckDB needs to return `TIMESTAMPTZ` values; only the author's older local
   `../database/.venv` lacks it.

```bash
cd ../database  # from this repository's root
unset RESEARCH_DATA_ROOT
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
- **`ingest`** prints the new snapshot ID. Its `--publisher-vintage` names the day of the
  fetch.
- **`doctor --verify-all`** re-hashes every fragment in the store, so it is slow. It must exit
  0 with no failed, missing or unreferenced fragment.

The author fetched on 2026-09-25 and ingested on 2026-09-28 (13:41 EDT, 17:41 UTC). The
2026-09-28 command was not recorded; it was equivalent to the one below. The block is the
command the author ran on 2026-10-03 at 23:14 EDT (2026-10-04 03:14 UTC) to repeat the
ingest, verbatim except that the `cd` to the database repository root is left out and the
line is broken for reading:

```bash
# in the database repository root
../short-term-extreme-weather-forecasting/.venv/bin/research-store ingest eccc_climate_hourly_observations \
  ResearchDataStore/downloads/eccc_climate_hourly_observations/20260925T081258Z_6a06a98ed15f.tsv \
  --publisher-vintage 'MSC GeoMet climate-hourly (pygeoapi 0.20.0), retrieved 2026-09-25'
```

It printed the same snapshot ID, `snap_79a496ff47a1448da3a09bbda6a7ce94`, and the store
still held 1 run, 1 snapshot and 52 fragments of the dataset, so repeating the ingest adds
no run, snapshot or fragment.

A later fetch returns ECCC's current values, and ECCC revises them. When a response
differs:
- the ingester version's suffix, which fingerprints every response, differs from
  `1+selection.7a77b0c9…`;
- the counts can differ from the author's;
- a precipitation value that climate-hourly revised to another value, in an hour HLY01 also
  observed, stops the workflow at its agreement check.

Only a copy of the author's store is sure to give the author's record. The database's
ingestion report, `docs/ingestion-reports/2026-09-25-eccc-climate-hourly.md`, lists the
further checks and the values the author's fetch gives. The main ones are 225,689 rows in
52 fragments with 0 rejections, and a repeated ingest that prints the same snapshot ID.

This project was validated against a scratch copy of the store. Its snapshots were:
- climate-hourly `snap_bcd96b95…`;
- HLY01 `snap_82d74b0d…`, equal to the live HLY01 on every row;
- inventory `snap_633cc5a5…`.

The live store's snapshot IDs are the ones in the table above. Every run records the IDs it
read in `00_run_metadata.yaml` (`data_sources`).

The workflow refuses the store rather than guess. It stops before creating a run folder when:
- the installed `research_store` does not declare a dataset or variable (`KeyError`: the
  database checkout is not the one above);
- the store holds nothing of a dataset for the station and period (`ValueError`): the
  dataset is not ingested (the message names it and points here), or the period lies
  outside its record;
- a dataset has no observed value in the period;
- a variable is stored in another unit;
- the HLY01 and climate-hourly precipitation differ in an hour both observed.

The last check compares only the hours where both datasets have a value. There it catches a
clock that moved and a value that one dataset revised to another value. It lets through a
value revised to missing (the kind of revision ECCC made to 289 hours of July 2022), a
revision in an hour only HLY01 observed, and the same revision made in both datasets; each
of these changes the record, and only `verify_paper.py` notices it, as a change in a
published number. The store currently files HLY01 one hour late (a defect its registry
documents), and `preprocessing.PRECIPITATION_DELAY` (1 h) compensates. When the store
corrects HLY01, set that constant to zero.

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
   forest skips the forest's claims and still checks the paper's. All 22 claims (table
   below) passed on 2-epoch runs against the scratch store described above; those runs
   differed from the configuration shipped before stage 09 only in the epoch counts, the
   store path and the results folder. The live store holds climate-hourly since
   2026-09-28. The shipped configuration's record loads from it with the published 87,617 observed and 7,132 wet
   hours. The full run of the configuration shipped before stage 09 was added, against the
   live store, passed all 22 claims; see
   [migration.md](../doc/migration.md#official-full-run-against-the-live-store). So did a
   2-epoch run with stage 09 enabled, against the live store on 2026-10-04.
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

**Runs saved before stage 09 are refused.** The scripts validate a run's saved settings
against the current schema, which requires `analysis.forecasting.multivariate_lstm`. A run
saved before stage 09 was added lacks it, so both scripts (and the notebook) stop with
"analysis.forecasting.multivariate_lstm Field required". That includes the official full run
`Extreme rainfall forecasting -- 20261003_234741 -- 7091`. Its verification is already
recorded: `verify_paper.py` printed ALL PASS on the 22 claims (see
[migration.md](../doc/migration.md#official-full-run-against-the-live-store)). The schema is
deliberately not loosened for old runs. To re-check such a run, run the scripts of the tag
`paper-run-7091` (commit `acb8daf`, the last commit before stage 09) from a folder outside the
repository; start in this repository's root. The folder below is an example: any empty folder
outside the repository works, and `tar -C` needs it to exist.

```bash
mkdir -p ~/Developer/paper-run-7091
git archive paper-run-7091 src scripts | tar -x -C ~/Developer/paper-run-7091
PAPER_RUN="data/results/Extreme rainfall forecasting -- 20261003_234741 -- 7091" \
  .venv/bin/python ~/Developer/paper-run-7091/scripts/verify_paper.py
```

On 2026-10-04 this printed ALL PASS on the 22 claims for that run, and again from the tag on
2026-10-06. To check the paper with the current code, make a new full run.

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
  with the scratch store above. The live store is expected to give the same: its HLY01
  equals the scratch copy, and its climate-hourly was ingested from the same fetch, with the
  rehearsal's ingester version, registry hash and dataset digest:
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
- **Not reproducible:** the published LSTM figures.
  - They came from an unseeded 200-epoch run that the notebook does not record.
  - A new run's loss, precision, recall and testing figures have the published styling but
    different curves.
  - No LSTM score is a paper claim.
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
