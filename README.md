# BET5 - Crash Data Logger

Tools for capturing crash-game round data and preparing it for analysis.

## Project files

- `Crash_Screen_Logger.py` and the numbered `Crash Screen Logger` scripts: screen/OCR-based logging versions.
- `Data_logger.py`: logger implementation.
- `crash_game_capture.ipynb`: optional browser-based capture and parsing workflow.
- `dataset_builder.py`: builds feature datasets from logged rounds.
- `profiles.json`: screen and OCR configuration.
- `data/`: example datasets and metadata.
- `data/external/`: separately sourced datasets with provenance and field limitations; these are not merged into model-training data.
- `training/train_next_multiplier.py`: builds chronological training samples and fits source-specific XGBoost and CNN-BiLSTM models.
- `sample.ipynb`: analysis notebook.

## Train next-multiplier models

Install the training dependencies and run both models from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements-training.txt
.\.venv\Scripts\python.exe -m training.train_next_multiplier
```

The trainer uses the local `games.csv`/`bets.csv` pair and the external 1XBET multiplier file as separate sources, writes prepared round-feature CSVs under `data/training/`, and saves model artifacts and chronological test metrics under `models/next_multiplier/`. Details, output fields, and data limitations are in [`training/README.md`](./training/README.md).

For a separate local dashboard that watches OCR results, synchronizes a guess to a calibrated countdown, and tracks feedback, first run `.\.venv\Scripts\python.exe -m training.prediction_lab --calibrate-countdown`, then `.\.venv\Scripts\python.exe -m training.prediction_lab`. The dashboard does not automate gameplay or betting; see [`training/README.md`](./training/README.md) for its limits.

## Browser capture setup

Install the notebook dependencies (`playwright`, `pandas`, `openpyxl`, and `nest_asyncio`), then install Chromium with `playwright install chromium`. Set `GAME_URL` to a fresh launch URL from a browser session you are authorized to use. If needed, provide a Playwright storage-state file through `PLAYWRIGHT_COOKIES`; keep that file private and do not commit it.

Run `crash_game_capture.ipynb` from top to bottom. Capture outputs and session files are local and excluded from Git.

Only collect data from accounts and games you are authorized to access, and follow the operator's terms of service.
