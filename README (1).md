# Crash Game Data Capture Bot

A Jupyter notebook ([`crash_game_capture.ipynb`](crash_game_capture.ipynb)) that extracts live
data from the crash game at `launchdigi-z387t73p-alt68.click` (gid=2014, host: arianbet.com)
into a clean CSV + Excel dataset.

## What it collects

| Data | Where it comes from |
|---|---|
| Crash multiplier of each session | History strip in the page DOM **and** network JSON |
| Game / round ID | Network traffic (WebSocket frames / HTTP JSON) |
| Number of players betting | Network JSON (`playerCount`-style fields) |
| Bet amounts (any format: per-player, total) | Network JSON (`betAmount`, `totalBet`, `stake`… fields) |

## Why the bot runs on *your* machine

The launch URL is **session-bound**: an `oid` token is issued only to your
logged-in browser. From outside it returns *"The Operator Can not Be Verified - Wrong
Operator Id"* (verified). The notebook therefore opens the game in a local headless
Chromium with **your** fresh session and hooks all its traffic — that is the only reliable
way, because this platform has no public API.

## Setup

```bash
pip install playwright pandas openpyxl nest_asyncio
playwright install chromium
jupyter notebook crash_game_capture.ipynb
```

### Give the bot your valid session (either way works)

1. **Fresh URL**: log in on arianbet.com, launch the crash game, copy the complete URL
   from the address bar (it contains a fresh `oid=…`), paste it into `GAME_URL` in cell 2.
2. **Storage state (more robust — includes cookies)**:
   ```bash
   playwright codegen --save-storage=state.json   # log in manually, then close
   ```
   then run the notebook with the env var set, or put `"state.json"` in `STORAGE_STATE`:
   ```bash
   PLAYWRIGHT_COOKIES=state.json jupyter notebook
   ```

## Run

Execute the cells top to bottom:

1. Cell 6 opens the game and records for `CAPTURE_SECONDS` (default 300 s — raise it to
   collect many rounds).
2. Cell 7 saves **every** captured message to `raw_messages.jsonl` (nothing is lost while
   you tune the parser — you can re-parse without capturing again).
3. Cells 8–9 build the tidy DataFrame and write **`crash_data.csv`** and
   **`crash_data.xlsx`** (sheet `crash_rounds` = clean dataset, sheet `raw_log` = every
   captured payload).

## Adapting to the real field names

The parser matches keys by pattern (`multiplier`, `crashPoint`, `roundId`, `playerCount`,
`betAmount`, `totalBet`, `stake`, …). If the vendor uses different names:

1. Open `raw_messages.jsonl` and find the real key names.
2. Add them to `KEY_PATTERNS` in cell 3.
3. Re-parse from the raw log (see the notebook's section 10) — **no second capture needed**.

If the history strip isn't found, inspect a past-multiplier element in the page
(right-click → Inspect) and put its CSS selector first in `HISTORY_SELECTORS`.

## Files

- `crash_game_capture.ipynb` — the bot notebook (10 steps, self-documenting)
- `crash_data.csv` / `crash_data.xlsx` — produced when you run it locally
- `raw_messages.jsonl` — full raw feed, your safety net

> ⚠️ Use only on accounts/games you are authorized to access and respect the operator's
> terms of service. Data collection for personal analysis is common, but automated
> scraping may violate the site's ToS.
