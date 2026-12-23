# The published LSTM run

The LSTM behind the paper's loss, precision, recall and testing figures was trained once, on
2025-06-08, for 200 epochs of batch 25 with 32-hour windows and 20 % of the windows held out.
The training was not seeded and the trained model was not kept, so the run cannot be repeated.
The conference notebook tracked it with MLflow, and these files are taken from that record: run
`ac371d2bfaa848dab3d92745d7612354`, under `IEEE-RTSI 2025 Conference/mlruns/` at commit
`4714f14`.

| File | Contents | Taken from |
|---|---|---|
| `training_history.csv` | Loss, precision and recall per epoch on the training and validation windows | The run's metric files, all digits |
| `confusion_matrix.csv` | The 8,759 test windows by actual and predicted class | The counts printed in the run's `confusion_matrix.png` |
| `testing_window.csv` | Actual and predicted class of the 24 test windows in the testing figure | The run's `rainfall_category_predictions.png` |

`tests/test_published_lstm_run.py` draws the four figures from these files and requires the
drawing to equal the published PDFs exactly.
