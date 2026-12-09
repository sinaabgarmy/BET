#!/usr/bin/env python3
"""Local OCR-fed next-round guess and feedback dashboard."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import sqlite3
import statistics
import threading
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Optional


ROOT = Path(__file__).resolve().parents[1]
WINDOW_SIZE = 14
MIN_HISTORY = 5
MIN_OCR_CONFIDENCE = 0.75
CALIBRATION_WINDOW = 20
MAX_LOG_CORRECTION = 0.75
LEARNING_RATE = 0.20
MAX_ERROR_STEP = 0.75


@dataclass(frozen=True)
class OcrRound:
    key: str
    timestamp: str
    round_number: str
    multiplier: Optional[float]
    confidence: Optional[float]
    cross_val: str
    accepted: bool
    reason: str


def read_ocr_rounds(path: Path) -> list[OcrRound]:
    if not path.is_file():
        return []

    required = {"Timestamp", "Round #", "Result Value", "OCR Conf", "Cross-Val"}
    rounds: list[OcrRound] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = required.difference(reader.fieldnames or [])
        if missing:
            raise ValueError(f"{path} is missing OCR columns: {', '.join(sorted(missing))}")

        for row_number, row in enumerate(reader, start=2):
            timestamp = (row.get("Timestamp") or "").strip()
            round_number = (row.get("Round #") or "").strip()
            raw_value = (row.get("Result Value") or "").strip()
            raw_confidence = (row.get("OCR Conf") or "").strip()
            cross_val = (row.get("Cross-Val") or "").strip()
            key_material = "\0".join(
                (str(row_number), timestamp, round_number, raw_value, raw_confidence, cross_val)
            )
            key = hashlib.sha256(key_material.encode("utf-8")).hexdigest()

            multiplier: Optional[float]
            confidence: Optional[float]
            try:
                multiplier = float(raw_value)
                if not math.isfinite(multiplier) or multiplier < 1.0:
                    multiplier = None
            except ValueError:
                multiplier = None
            try:
                confidence = float(raw_confidence)
                if not math.isfinite(confidence) or not 0 <= confidence <= 1:
                    confidence = None
            except ValueError:
                confidence = None

            reason = ""
            if multiplier is None:
                reason = "invalid multiplier"
            elif confidence is None:
                reason = "invalid OCR confidence"
            elif confidence < MIN_OCR_CONFIDENCE:
                reason = "OCR confidence below 0.75"
            elif cross_val.upper().startswith("MISMATCH"):
                reason = "live/history mismatch"
            elif (row.get("Color Check") or "").strip().upper() == "WARN":
                reason = "chip color validation warning"

            rounds.append(
                OcrRound(
                    key=key,
                    timestamp=timestamp,
                    round_number=round_number,
                    multiplier=multiplier,
                    confidence=confidence,
                    cross_val=cross_val,
                    accepted=not reason,
                    reason=reason,
                )
            )
    return rounds


class PredictionLab:
    """Poll the OCR WAL, grade one pending guess, and keep a small online calibration."""

    def __init__(self, data_dir: Path, database_path: Optional[Path] = None) -> None:
        self.data_dir = data_dir
        self.ocr_path = data_dir / "rounds_wal.csv"
        self.database_path = database_path or data_dir / "prediction_lab" / "feedback.sqlite3"
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._connection = sqlite3.connect(str(self.database_path), check_same_thread=False)
        self._connection.row_factory = sqlite3.Row
        self._connection.execute("PRAGMA journal_mode=WAL")
        self._connection.executescript(
            """
            CREATE TABLE IF NOT EXISTS metadata (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS ocr_rounds (
                row_key TEXT PRIMARY KEY,
                timestamp TEXT NOT NULL,
                round_number TEXT NOT NULL,
                multiplier REAL,
                confidence REAL,
                accepted INTEGER NOT NULL,
                reason TEXT NOT NULL
            );
            CREATE TABLE IF NOT EXISTS predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                created_at TEXT NOT NULL,
                estimate REAL NOT NULL,
                baseline REAL NOT NULL,
                log_correction REAL NOT NULL,
                source_count INTEGER NOT NULL,
                source_latest_timestamp TEXT NOT NULL,
                status TEXT NOT NULL,
                actual REAL,
                absolute_error REAL,
                absolute_log_error REAL,
                signed_log_error REAL,
                ocr_timestamp TEXT,
                observed_actual REAL,
                ocr_confidence REAL,
                review_reason TEXT
            );
            """
        )
        columns = {
            str(row["name"])
            for row in self._connection.execute("PRAGMA table_info(predictions)")
        }
        for column, definition in (
            ("observed_actual", "REAL"),
            ("ocr_confidence", "REAL"),
            ("review_reason", "TEXT"),
        ):
            if column not in columns:
                self._connection.execute(
                    f"ALTER TABLE predictions ADD COLUMN {column} {definition}"
                )
        self._connection.execute(
            """
            UPDATE predictions
            SET observed_actual = (
                    SELECT multiplier FROM ocr_rounds
                    WHERE timestamp = predictions.ocr_timestamp
                    ORDER BY rowid LIMIT 1
                ),
                ocr_confidence = (
                    SELECT confidence FROM ocr_rounds
                    WHERE timestamp = predictions.ocr_timestamp
                    ORDER BY rowid LIMIT 1
                ),
                review_reason = (
                    SELECT reason FROM ocr_rounds
                    WHERE timestamp = predictions.ocr_timestamp
                    ORDER BY rowid LIMIT 1
                )
            WHERE status = 'unverified' AND ocr_timestamp IS NOT NULL
            """
        )
        self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def _metadata(self, key: str) -> Optional[str]:
        row = self._connection.execute(
            "SELECT value FROM metadata WHERE key = ?", (key,)
        ).fetchone()
        return str(row["value"]) if row else None

    def _set_metadata(self, key: str, value: str) -> None:
        self._connection.execute(
            "INSERT INTO metadata (key, value) VALUES (?, ?) "
            "ON CONFLICT(key) DO UPDATE SET value = excluded.value",
            (key, value),
        )

    def _insert_round(self, result: OcrRound) -> None:
        self._connection.execute(
            """
            INSERT OR IGNORE INTO ocr_rounds
                (row_key, timestamp, round_number, multiplier, confidence, accepted, reason)
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                result.key,
                result.timestamp,
                result.round_number,
                result.multiplier,
                result.confidence,
                int(result.accepted),
                result.reason,
            ),
        )

    def _pending_prediction(self) -> Optional[sqlite3.Row]:
        return self._connection.execute(
            "SELECT * FROM predictions WHERE status = 'pending' ORDER BY id DESC LIMIT 1"
        ).fetchone()

    def _learn_from_error(self, signed_log_error: float, prediction_id: int) -> None:
        previous = self._metadata("log_bias")
        if previous is None:
            rows = self._connection.execute(
                """
                SELECT signed_log_error FROM predictions
                WHERE id != ? AND status IN ('scored', 'scored_manual')
                    AND signed_log_error IS NOT NULL
                ORDER BY id DESC LIMIT ?
                """,
                (prediction_id, CALIBRATION_WINDOW),
            ).fetchall()
            current = (
                statistics.fmean(float(row["signed_log_error"]) for row in rows)
                if rows
                else 0.0
            )
        else:
            current = float(previous)
        bounded_error = max(-MAX_ERROR_STEP, min(MAX_ERROR_STEP, signed_log_error))
        updated = current + LEARNING_RATE * bounded_error
        updated = max(-MAX_LOG_CORRECTION, min(MAX_LOG_CORRECTION, updated))
        self._set_metadata("log_bias", format(updated, ".12g"))

    def _grade_pending(self, result: OcrRound) -> None:
        prediction = self._pending_prediction()
        if prediction is None:
            return
        if not result.accepted or result.multiplier is None:
            self._connection.execute(
                """
                UPDATE predictions SET status = 'needs_confirmation',
                    observed_actual = ?, ocr_confidence = ?, review_reason = ?,
                    ocr_timestamp = ? WHERE id = ?
                """,
                (
                    result.multiplier,
                    result.confidence,
                    result.reason,
                    result.timestamp,
                    prediction["id"],
                ),
            )
            return

        actual = result.multiplier
        estimate = float(prediction["estimate"])
        signed_log_error = math.log(actual) - math.log(estimate)
        self._connection.execute(
            """
            UPDATE predictions
            SET status = 'scored', actual = ?, absolute_error = ?,
                absolute_log_error = ?, signed_log_error = ?, ocr_timestamp = ?
            WHERE id = ?
            """,
            (
                actual,
                abs(actual - estimate),
                abs(signed_log_error),
                signed_log_error,
                result.timestamp,
                prediction["id"],
            ),
        )
        self._learn_from_error(signed_log_error, int(prediction["id"]))

    def _log_correction(self) -> float:
        stored = self._metadata("log_bias")
        if stored is not None:
            return float(stored)
        rows = self._connection.execute(
            """
            SELECT signed_log_error FROM predictions
            WHERE status IN ('scored', 'scored_manual')
                AND signed_log_error IS NOT NULL
            ORDER BY id DESC LIMIT ?
            """,
            (CALIBRATION_WINDOW,),
        ).fetchall()
        if not rows:
            return 0.0
        correction = statistics.fmean(float(row["signed_log_error"]) for row in rows)
        return max(-MAX_LOG_CORRECTION, min(MAX_LOG_CORRECTION, correction))

    def _create_prediction(self) -> None:
        if self._pending_prediction() is not None:
            return
        history = self._connection.execute(
            """
            SELECT multiplier, timestamp FROM ocr_rounds
            WHERE accepted = 1 AND multiplier IS NOT NULL
            ORDER BY timestamp DESC, rowid DESC LIMIT ?
            """,
            (WINDOW_SIZE,),
        ).fetchall()
        if len(history) < MIN_HISTORY:
            return

        values = [float(row["multiplier"]) for row in history]
        baseline = float(statistics.median(values))
        correction = self._log_correction()
        estimate = math.exp(math.log(baseline) + correction)
        self._connection.execute(
            """
            INSERT INTO predictions
                (created_at, estimate, baseline, log_correction, source_count,
                 source_latest_timestamp, status)
            VALUES (?, ?, ?, ?, ?, ?, 'pending')
            """,
            (
                dt.datetime.now().astimezone().isoformat(timespec="milliseconds"),
                estimate,
                baseline,
                correction,
                len(history),
                str(history[0]["timestamp"]),
            ),
        )

    def confirm_prediction(self, prediction_id: int, actual: float) -> None:
        if not math.isfinite(actual) or actual < 1:
            raise ValueError("The confirmed multiplier must be a finite value of at least 1.00")

        with self._lock:
            prediction = self._connection.execute(
                "SELECT * FROM predictions WHERE id = ?", (prediction_id,)
            ).fetchone()
            if prediction is None:
                raise ValueError("Prediction was not found")
            if prediction["status"] not in {"needs_confirmation", "unverified"}:
                raise ValueError("Only OCR results awaiting confirmation can be corrected")
            timestamp = prediction["ocr_timestamp"]
            if not timestamp:
                raise ValueError("This prediction has no associated OCR result to confirm")

            estimate = float(prediction["estimate"])
            signed_log_error = math.log(actual) - math.log(estimate)
            source_round = self._connection.execute(
                """
                SELECT round_number FROM ocr_rounds
                WHERE timestamp = ? ORDER BY rowid LIMIT 1
                """,
                (timestamp,),
            ).fetchone()
            self._connection.execute(
                """
                INSERT OR IGNORE INTO ocr_rounds
                    (row_key, timestamp, round_number, multiplier, confidence, accepted, reason)
                VALUES (?, ?, ?, ?, 1.0, 1, '')
                """,
                (
                    f"manual-confirm:{prediction_id}",
                    timestamp,
                    str(source_round["round_number"]) if source_round else "",
                    actual,
                ),
            )
            self._connection.execute(
                """
                UPDATE predictions
                SET status = 'scored_manual', actual = ?, observed_actual = ?,
                    absolute_error = ?, absolute_log_error = ?, signed_log_error = ?
                WHERE id = ?
                """,
                (
                    actual,
                    actual,
                    abs(actual - estimate),
                    abs(signed_log_error),
                    signed_log_error,
                    prediction_id,
                ),
            )
            self._learn_from_error(signed_log_error, prediction_id)
            self._create_prediction()
            self._connection.commit()

    def poll_once(self) -> None:
        with self._lock:
            rounds = read_ocr_rounds(self.ocr_path)
            if not rounds:
                return

            last_seen = self._metadata("last_seen_key")
            keys = [result.key for result in rounds]
            if last_seen is None:
                for result in rounds:
                    self._insert_round(result)
                self._set_metadata("last_seen_key", rounds[-1].key)
            elif last_seen not in keys:
                pending = self._pending_prediction()
                if pending is not None:
                    self._connection.execute(
                        "UPDATE predictions SET status = 'cancelled' WHERE id = ?",
                        (pending["id"],),
                    )
                for result in rounds:
                    self._insert_round(result)
                self._set_metadata("last_seen_key", rounds[-1].key)
            else:
                new_results = rounds[keys.index(last_seen) + 1 :]
                for result in new_results:
                    self._grade_pending(result)
                    self._insert_round(result)
                    self._set_metadata("last_seen_key", result.key)

            self._create_prediction()
            self._connection.commit()

    def state(self) -> dict[str, object]:
        with self._lock:
            prediction = self._pending_prediction()
            recent = self._connection.execute(
                """
                SELECT id, created_at, estimate, actual, observed_actual,
                       absolute_error, absolute_log_error, status, ocr_timestamp,
                       ocr_confidence, review_reason
                FROM predictions ORDER BY id DESC LIMIT 20
                """
            ).fetchall()
            metrics = self._connection.execute(
                """
                SELECT COUNT(*) AS count, AVG(absolute_error) AS mae,
                       AVG(absolute_log_error) AS log_mae
                FROM predictions WHERE status IN ('scored', 'scored_manual')
                """
            ).fetchone()
            review_count = self._connection.execute(
                """
                SELECT COUNT(*) AS count FROM predictions
                WHERE status IN ('needs_confirmation', 'unverified')
                """
            ).fetchone()
            history = self._connection.execute(
                """
                SELECT COUNT(*) AS count,
                       MAX(CASE WHEN accepted = 1 THEN timestamp END) AS latest_clean_timestamp
                FROM ocr_rounds
                """
            ).fetchone()
            rejected = self._connection.execute(
                "SELECT COUNT(*) AS count FROM ocr_rounds WHERE accepted = 0"
            ).fetchone()

            current_guess = None
            if prediction is not None:
                current_guess = {
                    "multiplier": round(float(prediction["estimate"]), 3),
                    "baseline": round(float(prediction["baseline"]), 3),
                    "log_correction": round(float(prediction["log_correction"]), 4),
                    "created_at": prediction["created_at"],
                    "source_rounds": int(prediction["source_count"]),
                    "source_latest_timestamp": prediction["source_latest_timestamp"],
                }

            return {
                "status": (
                    "ready"
                    if current_guess is not None
                    else ("waiting_for_ocr" if self._metadata("last_seen_key") is None
                          else "collecting_clean_rounds")
                ),
                "guess": current_guess,
                "clean_round_count": int(
                    history["count"] - rejected["count"]
                ),
                "ocr_rows_seen": int(history["count"]),
                "rejected_ocr_rows": int(rejected["count"]),
                "predictions_awaiting_review": int(review_count["count"]),
                "latest_clean_timestamp": history["latest_clean_timestamp"],
                "feedback": {
                    "scored_predictions": int(metrics["count"]),
                    "mean_absolute_error": (
                        round(float(metrics["mae"]), 3) if metrics["mae"] is not None else None
                    ),
                    "mean_absolute_log_error": (
                        round(float(metrics["log_mae"]), 4)
                        if metrics["log_mae"] is not None
                        else None
                    ),
                    "recent_log_bias_correction": round(self._log_correction(), 4),
                },
                "method": (
                    "Median of up to 14 recent OCR-verified multipliers, with an online "
                    "log-error correction updated after every verified or manually confirmed result."
                ),
                "historical_models": (
                    "CNN-BiLSTM and XGBoost are not used: their latest chronological "
                    "evaluations failed the quality/freshness gate."
                ),
                "recent_predictions": [
                    {
                        "id": int(row["id"]),
                        "created_at": row["created_at"],
                        "estimate": round(float(row["estimate"]), 3),
                        "actual": (
                            round(float(row["actual"]), 3)
                            if row["actual"] is not None
                            else None
                        ),
                        "observed_actual": (
                            round(float(row["observed_actual"]), 3)
                            if row["observed_actual"] is not None
                            else None
                        ),
                        "ocr_confidence": (
                            round(float(row["ocr_confidence"]), 3)
                            if row["ocr_confidence"] is not None
                            else None
                        ),
                        "review_reason": row["review_reason"],
                        "absolute_error": (
                            round(float(row["absolute_error"]), 3)
                            if row["absolute_error"] is not None
                            else None
                        ),
                        "absolute_log_error": (
                            round(float(row["absolute_log_error"]), 4)
                            if row["absolute_log_error"] is not None
                            else None
                        ),
                        "status": row["status"],
                        "ocr_timestamp": row["ocr_timestamp"],
                    }
                    for row in recent
                ],
            }


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Crash Prediction Lab</title>
<style>
body{margin:0;background:#0b1120;color:#e5e7eb;font:16px/1.5 system-ui,sans-serif}
main{max-width:980px;margin:36px auto;padding:0 20px}
.card{background:#121c2f;border:1px solid #26344d;border-radius:14px;padding:20px;margin:16px 0}
.muted{color:#9aa8bd}.warning{color:#fbbf24}.guess{font-size:clamp(48px,10vw,88px);font-weight:750;color:#67e8f9}
.row{display:flex;gap:24px;flex-wrap:wrap}.metric{min-width:145px}table{width:100%;border-collapse:collapse}
th,td{text-align:left;padding:9px 7px;border-bottom:1px solid #26344d}th{color:#9aa8bd}
</style></head>
<body><main>
<h1>Crash Prediction Lab</h1>
<p class="warning">Experimental guess only. Crash outcomes may be random; this is not betting advice.</p>
<section class="card"><div class="muted" id="status">Connecting to OCR log…</div>
<div class="guess" id="guess">—</div><div id="guess-note" class="muted"></div></section>
<section class="card"><h2>Feedback and learning</h2>
<div class="row"><div class="metric"><div class="muted">Scored guesses</div><strong id="scored">0</strong></div>
<div class="metric"><div class="muted">Mean absolute error</div><strong id="mae">—</strong></div>
<div class="metric"><div class="muted">Mean log error</div><strong id="log-mae">—</strong></div>
<div class="metric"><div class="muted">Recent log correction</div><strong id="bias">0</strong></div></div>
<p id="method" class="muted"></p><p id="models" class="muted"></p></section>
<section class="card"><h2>Recent guesses</h2><table><thead><tr>
<th>Time</th><th>Guess</th><th>OCR result</th><th>Absolute error</th><th>Status</th><th>Verify OCR</th>
</tr></thead><tbody id="history"></tbody></table></section>
<p class="muted" id="ocr-count"></p>
</main><script>
const text=(id,value)=>{document.getElementById(id).textContent=value};
function cell(row,value){const td=document.createElement('td');td.textContent=value;row.appendChild(td)}
async function refresh(){try{
 const response=await fetch('/api/state',{cache:'no-store'});const d=await response.json();
 text('status',d.status==='ready'?'Guess ready for the next round':d.status==='waiting_for_ocr'?'Waiting for the OCR logger to write rounds_wal.csv':d.predictions_awaiting_review?`${d.predictions_awaiting_review} OCR result(s) need verification`:'Collecting at least five clean OCR rounds');
 text('guess',d.guess?`${d.guess.multiplier.toFixed(2)}x`:'—');
 text('guess-note',d.guess?`Median baseline ${d.guess.baseline.toFixed(2)}x; learned correction ${d.guess.log_correction>=0?'+':''}${d.guess.log_correction.toFixed(4)}; based on ${d.guess.source_rounds} clean results. Issued ${d.guess.created_at}.`:'A guess appears after enough high-confidence OCR results.');
 text('scored',d.feedback.scored_predictions);
 text('mae',d.feedback.mean_absolute_error===null?'—':`${d.feedback.mean_absolute_error.toFixed(2)}x`);
 text('log-mae',d.feedback.mean_absolute_log_error===null?'—':d.feedback.mean_absolute_log_error.toFixed(4));
 text('bias',d.feedback.recent_log_bias_correction.toFixed(4));
 text('method',d.method);text('models',d.historical_models);
 text('ocr-count',`OCR rows: ${d.ocr_rows_seen}; clean: ${d.clean_round_count}; rejected: ${d.rejected_ocr_rows}.`);
 const body=document.getElementById('history');body.replaceChildren();
 for(const item of d.recent_predictions){const row=document.createElement('tr');
  cell(row,item.created_at);cell(row,`${item.estimate.toFixed(2)}x`);
  cell(row,item.actual===null?(item.observed_actual===null?'—':`${item.observed_actual.toFixed(2)}x (OCR)`):`${item.actual.toFixed(2)}x`);
  cell(row,item.absolute_error===null?'—':`${item.absolute_error.toFixed(2)}x`);
  cell(row,item.status);
  const action=document.createElement('td');
  if((item.status==='needs_confirmation'||item.status==='unverified')&&item.ocr_timestamp){
   const input=document.createElement('input');input.type='number';input.min='1';input.step='0.01';
   input.value=item.observed_actual===null?'':item.observed_actual;
   input.setAttribute('aria-label',`Correct multiplier for guess ${item.id}`);
   const button=document.createElement('button');button.textContent='Confirm';
   button.onclick=()=>confirmResult(item.id,input.value);
   action.append(input,button);
   if(item.review_reason)action.title=item.review_reason;
  }else{action.textContent='—'}
  row.appendChild(action);body.appendChild(row)}
 }catch(error){text('status',`Dashboard update failed: ${error.message}`)}}
async function confirmResult(id,value){try{
 const response=await fetch('/api/confirm',{method:'POST',headers:{'Content-Type':'application/json'},
  body:JSON.stringify({prediction_id:id,actual:Number(value)})});
 const result=await response.json();if(!response.ok)throw new Error(result.error||'Confirmation failed');
 await refresh();
 }catch(error){text('status',`Could not confirm result: ${error.message}`)}}
refresh();setInterval(refresh,1000);
</script></body></html>"""


def make_handler(lab: PredictionLab):
    class Handler(BaseHTTPRequestHandler):
        def _send_json(self, status_code: int, payload: dict[str, object]) -> None:
            body = json.dumps(payload, allow_nan=False).encode("utf-8")
            self.send_response(status_code)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:
            if self.path == "/":
                body = PAGE.encode("utf-8")
                content_type = "text/html; charset=utf-8"
            elif self.path == "/api/state":
                body = json.dumps(lab.state(), allow_nan=False).encode("utf-8")
                content_type = "application/json; charset=utf-8"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:
            if self.path != "/api/confirm":
                self.send_error(404)
                return
            try:
                body_size = int(self.headers.get("Content-Length", "0"))
                if not 1 <= body_size <= 1024:
                    raise ValueError("Request body must be between 1 and 1024 bytes")
                payload = json.loads(self.rfile.read(body_size))
                prediction_id = int(payload["prediction_id"])
                actual = float(payload["actual"])
                lab.confirm_prediction(prediction_id, actual)
            except (KeyError, TypeError, ValueError) as exc:
                self._send_json(400, {"error": str(exc)})
                return
            self._send_json(200, {"state": lab.state()})

        def log_message(self, *_: object) -> None:
            return

    return Handler


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Run a local OCR-fed next-round guess and feedback dashboard."
    )
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--poll-interval", type=float, default=0.25)
    parser.add_argument("--no-browser", action="store_true")
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if not 1 <= args.port <= 65535:
        raise SystemExit("--port must be between 1 and 65535")
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        raise SystemExit("--poll-interval must be positive")

    lab = PredictionLab(args.data_dir)
    lab.poll_once()
    server = ThreadingHTTPServer(("127.0.0.1", args.port), make_handler(lab))
    server.daemon_threads = True
    url = f"http://127.0.0.1:{args.port}/"

    stop_event = threading.Event()

    def poll_loop() -> None:
        while not stop_event.is_set():
            lab.poll_once()
            stop_event.wait(args.poll_interval)

    poller = threading.Thread(target=poll_loop, name="ocr-prediction-poller", daemon=True)
    poller.start()
    print(f"Prediction Lab: {url}")
    print(f"Watching OCR rounds: {lab.ocr_path.resolve()}")
    print("Press Ctrl+C to stop; no game controls or bets are automated.")
    if not args.no_browser:
        webbrowser.open(url)

    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping Prediction Lab.")
    finally:
        stop_event.set()
        poller.join()
        server.server_close()
        lab.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
