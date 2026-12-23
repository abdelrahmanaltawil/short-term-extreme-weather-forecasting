# The LSTM run of 2025-06-08

This is the only full LSTM run of the conference notebook whose record was kept. **It is not the
run in the paper.** The paper's loss, precision and recall figures were drawn on 2025-05-20,
before the notebook tracked its runs, and only the figures of that run remain
([../figures/](../figures/)).

This run trained for 200 epochs of batch 25 with 32-hour windows and 20 % of the windows held
out. The training was not seeded and the trained model was not kept, so it cannot be repeated.
The files are taken from the notebook's MLflow record: run `ac371d2bfaa848dab3d92745d7612354`,
under `IEEE-RTSI 2025 Conference/mlruns/` at commit `4714f14`.

| File | Contents | Taken from |
|---|---|---|
| `training_history.csv` | Loss, precision and recall per epoch on the training and validation windows | The run's metric files, all digits |
| `confusion_matrix.csv` | The 8,759 test windows by actual and predicted class | The counts printed in the run's `confusion_matrix.png` |
| `testing_window.csv` | Actual and predicted class of the 24 test windows in the testing figure | The run's `rainfall_category_predictions.png` |
| `figures/` | The run's loss, precision, recall and testing figures | `IEEE-RTSI 2025 Conference/Results/` at the same commit |

`tests/test_archived_lstm_run.py` draws the four figures from the tables and requires the drawing
to equal the PDFs in `figures/` exactly.
