# BET5 - Crash Data Logger

Tools for capturing crash-game round data and preparing it for analysis.

## Project files

- `Crash_Screen_Logger.py` and the numbered `Crash Screen Logger` scripts: screen/OCR-based logging versions.
- `Data_logger.py`: logger implementation.
- `crash_game_capture.ipynb`: optional browser-based capture and parsing workflow.
- `dataset_builder.py`: builds feature datasets from logged rounds.
- `profiles.json`: screen and OCR configuration.
- `data/`: example datasets and metadata.
- `sample.ipynb`: analysis notebook.

## Browser capture setup

Install the notebook dependencies (`playwright`, `pandas`, `openpyxl`, and `nest_asyncio`), then install Chromium with `playwright install chromium`. Set `GAME_URL` to a fresh launch URL from a browser session you are authorized to use. If needed, provide a Playwright storage-state file through `PLAYWRIGHT_COOKIES`; keep that file private and do not commit it.

Run `crash_game_capture.ipynb` from top to bottom. Capture outputs and session files are local and excluded from Git.

Only collect data from accounts and games you are authorized to access, and follow the operator's terms of service.
