# Next-multiplier training

Run from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe -m training.train_next_multiplier
```

The trainer reads `data/games.csv`, aggregates `data/bets.csv` in a streaming pass, and reads `data/external/aviator_1xbet_multipliers.csv`. It ignores `games.csv.zip` because it is a duplicate archive of `games.csv`. It never exports bet usernames or user IDs; those identifiers are used only transiently to count distinct winners per game and are pseudonymized in a temporary SQLite database that is deleted when aggregation finishes.

Outputs:

- `data/training/games_round_features.csv`
- `data/training/aviator_1xbet_round_features.csv`
- `models/next_multiplier/training_report.json`
- `models/next_multiplier/latest_predictions.json`
- One XGBoost JSON model, one CNN-BiLSTM PyTorch checkpoint, and a scaler file per source.

The two game sources are trained separately: the local 2020 dataset contains round-level bettor/bet counts and winning-bet records, while the external 1XBET dataset contains multipliers only. Features from each completed round are used to predict the following round; future-round fields are not inputs. Evaluation uses chronological 70/15/15 train/validation/test splits and includes median and last-result baselines. The final saved models are refit on all rows after the held-out evaluation.

The winning-user count is only a proxy for people cashing out: it counts distinct `user_id` values whose row has `bet_status=win`. The project has only 42 cleaned OCR rounds, which is not enough for meaningful model evaluation, so those rows are reported as excluded rather than mixed into these larger sources.

The trainer withholds point estimates unless a model's chronological test raw-MAE and log-MAE each improve by at least 1% over the training-median baseline, its raw R² is positive, and the newest source round is no more than seven days old. Change the freshness limit with `--max-data-age-days`. This is a minimum quality gate, not proof that future outcomes are predictable or that a model can improve betting results.

Optional controls include `--sequence-length`, `--epochs` (default maximum 50 for CNN-BiLSTM), `--patience`, `--batch-size`, `--xgb-rounds`, `--threads`, `--max-data-age-days`, `--games`, `--bets`, `--external`, `--prepared-dir`, and `--output-dir`. CNN training still uses validation-based early stopping, so it may stop before the 50-epoch ceiling when validation loss no longer improves.

## Live OCR Prediction Lab

First calibrate the numeric countdown region once (select tightly around the displayed digit in the OpenCV window):

```powershell
.\.venv\Scripts\python.exe -m training.prediction_lab --calibrate-countdown
```

Then run the separate local dashboard alongside the OCR logger:

```powershell
.\.venv\Scripts\python.exe -m training.prediction_lab
```

It watches `data/rounds_wal.csv` and opens `http://127.0.0.1:8765`. After five clean OCR rounds, it issues one estimate for the next round only. When the logger-generated `xgboost_dataset.xlsx`, `cnn_bilstm_dataset.xlsx`, and source `crash_logger.xlsx` are present in `data/`, the Lab trains XGBoost and CNN-BiLSTM candidates using their chronological Train and Val sheets, evaluates them on Test, and promotes a model only when it beats the training-median baseline on both validation and held-out test MAE. Otherwise, it clearly reports and uses the median baseline. The report and local model files are saved under `data/prediction_lab/models/`; the Lab checks workbook fingerprints at startup and retrains when either training workbook has changed. Restart the Lab after exporting new datasets.

Each next-round forecast is saved in `data/prediction_lab/feedback.sqlite3` and scored against the next clean OCR result. The Lab records absolute error and percentage error (absolute error divided by the verified actual), then applies a bounded online log-error correction to later forecasts for that same model version. Low-confidence OCR, color warnings, and live/history mismatches are held for manual confirmation; confirming a value updates the stored round and trains the correction only after confirmation.

The dashboard reports held-out Test MAPE (mean absolute percentage error) and the percentage of Test guesses within ±20% relative error. These are retrospective dataset metrics, not probabilities that a future guess is correct. The dashboard also shows the Lab's running percentage error as verified outcomes arrive. Empirical 80% error ranges, when enough scored examples exist, describe past errors and are not guarantees.

If new logger rounds should be included in model training, regenerate the datasets first:

```powershell
.\.venv\Scripts\python.exe .\Crash_Screen_Logger.py --export-datasets
```

The saved workbook splits are used as supplied; the Lab does not overwrite the source or dataset workbooks. A small or noisy chronological test split may not support a learned model, in which case the baseline remains active. Crash outcomes may be random; no model can guarantee a correct prediction or make betting safe. Countdown OCR timing depends on the selected region, screen capture, and OCR latency; verify the displayed sync status and keep the manual action available.
