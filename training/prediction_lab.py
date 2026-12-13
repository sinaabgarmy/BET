#!/usr/bin/env python3
"""Local OCR-fed next-round guess and feedback dashboard."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import re
import sqlite3
import statistics
import sys
import threading
import time
import webbrowser
from dataclasses import dataclass
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import TYPE_CHECKING, Optional

if TYPE_CHECKING:
    from training.ocr_dataset_model import CrashLoggerForecaster


ROOT = Path(__file__).resolve().parents[1]
WINDOW_SIZE = 14
MIN_HISTORY = 5
FORECAST_HORIZONS = 1
MIN_OCR_CONFIDENCE = 0.75
CALIBRATION_WINDOW = 20
INTERVAL_WINDOW = 40
MIN_INTERVAL_SCORES = 10
MAX_LOG_CORRECTION = 0.75
LEARNING_RATE = 0.20
MAX_ERROR_STEP = 0.75
COUNTDOWN_RE = re.compile(r"^[1-5]$")


def parse_countdown_value(raw: str) -> Optional[int]:
    match = COUNTDOWN_RE.fullmatch(re.sub(r"\s+", "", raw or ""))
    return int(match.group()) if match else None


class CountdownDebouncer:
    def __init__(self, stable_reads: int = 2, reset_after_seconds: float = 1.2) -> None:
        self.stable_reads = stable_reads
        self.reset_after_seconds = reset_after_seconds
        self.active = False
        self.candidate: Optional[int] = None
        self.streak = 0
        self.last_value: Optional[int] = None
        self.last_seen = 0.0

    def update(self, value: Optional[int], now: float) -> Optional[int]:
        if value is None:
            if self.active and now - self.last_seen >= self.reset_after_seconds:
                self.active = False
                self.last_value = None
            self.candidate = None
            self.streak = 0
            return None

        self.last_seen = now
        if self.active:
            if value == 5 and self.last_value is not None and self.last_value <= 3:
                self.active = False
                self.candidate = 5
                self.streak = 1
                self.last_value = 5
                return None
            self.last_value = value
            return None

        if value == self.candidate:
            self.streak += 1
        else:
            self.candidate = value
            self.streak = 1
        if self.streak < self.stable_reads:
            return None

        self.active = True
        self.last_value = value
        return value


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

    def __init__(
        self,
        data_dir: Path,
        database_path: Optional[Path] = None,
        forecaster: Optional["CrashLoggerForecaster"] = None,
    ) -> None:
        self.data_dir = data_dir
        self.ocr_path = data_dir / "rounds_wal.csv"
        self.database_path = database_path or data_dir / "prediction_lab" / "feedback.sqlite3"
        self.forecaster = forecaster
        self.database_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()
        self._countdown_status = {
            "enabled": False,
            "message": "Countdown not calibrated; use manual sync or calibrate the countdown region.",
            "value": None,
            "last_sync_at": None,
            "error": None,
        }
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
                review_reason TEXT,
                horizon INTEGER NOT NULL DEFAULT 1,
                source_round_id INTEGER,
                ocr_row_key TEXT,
                interval_low REAL,
                interval_high REAL,
                interval_sample_count INTEGER NOT NULL DEFAULT 0,
                absolute_percentage_error REAL,
                model_name TEXT,
                model_id TEXT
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
            ("horizon", "INTEGER NOT NULL DEFAULT 1"),
            ("source_round_id", "INTEGER"),
            ("ocr_row_key", "TEXT"),
            ("interval_low", "REAL"),
            ("interval_high", "REAL"),
            ("interval_sample_count", "INTEGER NOT NULL DEFAULT 0"),
            ("absolute_percentage_error", "REAL"),
            ("model_name", "TEXT"),
            ("model_id", "TEXT"),
        ):
            if column not in columns:
                self._connection.execute(
                    f"ALTER TABLE predictions ADD COLUMN {column} {definition}"
                )
        if "horizon" not in columns:
            self._connection.execute(
                """
                UPDATE predictions
                SET source_round_id = (
                    SELECT rowid FROM ocr_rounds
                    WHERE timestamp = predictions.source_latest_timestamp
                    ORDER BY rowid DESC LIMIT 1
                )
                WHERE status IN ('scored', 'scored_manual')
                """
            )
            self._connection.execute(
                "UPDATE predictions SET status = 'superseded' WHERE status = 'pending'"
            )
        self._connection.execute(
            """
            UPDATE predictions
            SET absolute_percentage_error = 100.0 * absolute_error / actual
            WHERE absolute_percentage_error IS NULL
                AND absolute_error IS NOT NULL AND actual > 0
            """
        )
        self._connection.execute(
            """
            UPDATE predictions SET status = 'superseded'
            WHERE horizon > 1 AND status IN ('pending', 'needs_confirmation', 'unverified')
            """
        )
        self._connection.execute(
            """
            UPDATE predictions
            SET ocr_row_key = (
                SELECT row_key FROM ocr_rounds
                WHERE timestamp = predictions.ocr_timestamp
                ORDER BY rowid DESC LIMIT 1
            )
            WHERE ocr_row_key IS NULL AND ocr_timestamp IS NOT NULL
            """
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
        self._connection.execute(
            """
            CREATE UNIQUE INDEX IF NOT EXISTS idx_pending_forecast_origin
            ON predictions(source_round_id, horizon)
            WHERE status = 'pending' AND source_round_id IS NOT NULL
            """
        )
        self._connection.commit()

    def close(self) -> None:
        with self._lock:
            self._connection.close()

    def set_countdown_status(
        self,
        message: str,
        value: Optional[int] = None,
        last_sync_at: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        with self._lock:
            if last_sync_at is None:
                last_sync_at = self._countdown_status["last_sync_at"]
            self._countdown_status = {
                "enabled": True,
                "message": message,
                "value": value,
                "last_sync_at": last_sync_at,
                "error": error,
            }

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

    def _insert_round(self, result: OcrRound) -> int:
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
        row = self._connection.execute(
            "SELECT rowid FROM ocr_rounds WHERE row_key = ?", (result.key,)
        ).fetchone()
        if row is None:
            raise RuntimeError(f"Could not load persisted OCR row {result.key}")
        return int(row["rowid"])

    @staticmethod
    def _calibration_key(model_id: Optional[str], horizon: int) -> str:
        if model_id and model_id != "median_online":
            return f"log_bias_{model_id}"
        return "log_bias" if horizon == 1 else f"log_bias_h{horizon}"

    def _learn_from_error(
        self,
        signed_log_error: float,
        prediction_id: int,
        horizon: int,
        model_id: Optional[str],
    ) -> None:
        key = self._calibration_key(model_id, horizon)
        previous = self._metadata(key)
        if previous is None:
            rows = self._connection.execute(
                """
                SELECT signed_log_error FROM predictions
                WHERE id != ? AND status IN ('scored', 'scored_manual')
                    AND signed_log_error IS NOT NULL AND horizon = ?
                    AND (model_id = ? OR (? = 'median_online' AND model_id IS NULL))
                ORDER BY id DESC LIMIT ?
                """,
                (
                    prediction_id,
                    horizon,
                    model_id or "median_online",
                    model_id or "median_online",
                    CALIBRATION_WINDOW,
                ),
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
        self._set_metadata(key, format(updated, ".12g"))

    def _grade_forecasts(self, result: OcrRound, round_id: int) -> None:
        forecasts = self._connection.execute(
            """
            SELECT * FROM predictions
            WHERE status = 'pending' AND horizon = 1 AND source_round_id + horizon = ?
            ORDER BY horizon
            """,
            (round_id,),
        ).fetchall()
        for prediction in forecasts:
            if not result.accepted or result.multiplier is None:
                self._connection.execute(
                    """
                    UPDATE predictions SET status = 'needs_confirmation',
                        observed_actual = ?, ocr_confidence = ?, review_reason = ?,
                        ocr_timestamp = ?, ocr_row_key = ?
                    WHERE id = ?
                    """,
                    (
                        result.multiplier,
                        result.confidence,
                        result.reason,
                        result.timestamp,
                        result.key,
                        prediction["id"],
                    ),
                )
                continue

            actual = result.multiplier
            estimate = float(prediction["estimate"])
            signed_log_error = math.log(actual) - math.log(estimate)
            absolute_error = abs(actual - estimate)
            self._connection.execute(
                """
                UPDATE predictions
                SET status = 'scored', actual = ?, absolute_error = ?,
                    absolute_percentage_error = ?,
                    absolute_log_error = ?, signed_log_error = ?, ocr_timestamp = ?,
                    ocr_row_key = ?
                WHERE id = ?
                """,
                (
                    actual,
                    absolute_error,
                    100.0 * absolute_error / actual,
                    abs(signed_log_error),
                    signed_log_error,
                    result.timestamp,
                    result.key,
                    prediction["id"],
                ),
            )
            self._learn_from_error(
                signed_log_error,
                int(prediction["id"]),
                int(prediction["horizon"]),
                str(prediction["model_id"] or "median_online"),
            )

    def _log_correction(self, horizon: int = 1, model_id: Optional[str] = None) -> float:
        key = self._calibration_key(model_id, horizon)
        stored = self._metadata(key)
        if stored is not None:
            return float(stored)
        rows = self._connection.execute(
            """
            SELECT signed_log_error FROM predictions
            WHERE status IN ('scored', 'scored_manual')
                AND signed_log_error IS NOT NULL AND horizon = ?
                AND (model_id = ? OR (? = 'median_online' AND model_id IS NULL))
            ORDER BY id DESC LIMIT ?
            """,
            (
                horizon,
                model_id or "median_online",
                model_id or "median_online",
                CALIBRATION_WINDOW,
            ),
        ).fetchall()
        if not rows:
            return 0.0
        correction = statistics.fmean(float(row["signed_log_error"]) for row in rows)
        return max(-MAX_LOG_CORRECTION, min(MAX_LOG_CORRECTION, correction))

    def _historical_error_interval(
        self, estimate: float, horizon: int
    ) -> tuple[Optional[float], Optional[float], int]:
        rows = self._connection.execute(
            """
            SELECT signed_log_error FROM predictions
            WHERE status IN ('scored', 'scored_manual')
                AND signed_log_error IS NOT NULL AND horizon = ?
            ORDER BY id DESC LIMIT ?
            """,
            (horizon, INTERVAL_WINDOW),
        ).fetchall()
        errors = [float(row["signed_log_error"]) for row in rows]
        sample_count = len(errors)
        if sample_count < MIN_INTERVAL_SCORES:
            return None, None, sample_count

        quantiles = statistics.quantiles(errors, n=10, method="inclusive")
        center = math.log(estimate)
        lower = max(
            1.0,
            math.exp(min(math.log(sys.float_info.max), center + quantiles[0])),
        )
        upper = math.exp(
            min(math.log(sys.float_info.max), center + quantiles[-1])
        )
        return lower, max(lower, upper), sample_count

    def _insert_forecast(
        self, source_round_id: int, source_timestamp: str, values: list[float], horizon: int
    ) -> None:
        existing = self._connection.execute(
            """
            SELECT 1 FROM predictions
            WHERE source_round_id = ? AND horizon = ?
                AND status IN ('pending', 'needs_confirmation', 'scored', 'scored_manual')
            LIMIT 1
            """,
            (source_round_id, horizon),
        ).fetchone()
        if existing:
            return

        history_median = float(statistics.median(values))
        model_id = self.forecaster.model_id if self.forecaster is not None else "median_online"
        model_name = (
            self.forecaster.selected_model if self.forecaster is not None else "online_median"
        )
        baseline = (
            self.forecaster.predict_next(self.data_dir / "crash_logger.xlsx")
            if self.forecaster is not None
            else history_median
        )
        correction = self._log_correction(horizon, model_id)
        estimate = math.exp(math.log(baseline) + correction)
        interval_low, interval_high, interval_count = self._historical_error_interval(
            estimate, horizon
        )
        self._connection.execute(
            """
            INSERT INTO predictions
                (created_at, estimate, baseline, log_correction, source_count,
                 source_latest_timestamp, status, horizon, source_round_id,
                 interval_low, interval_high, interval_sample_count,
                 model_name, model_id)
            VALUES (?, ?, ?, ?, ?, ?, 'pending', ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dt.datetime.now().astimezone().isoformat(timespec="milliseconds"),
                estimate,
                baseline,
                correction,
                len(values),
                source_timestamp,
                horizon,
                source_round_id,
                interval_low,
                interval_high,
                interval_count,
                model_name,
                model_id,
            ),
        )

    def _create_forecast_batch(self) -> None:
        latest = self._connection.execute(
            "SELECT rowid, timestamp FROM ocr_rounds ORDER BY rowid DESC LIMIT 1"
        ).fetchone()
        if latest is None:
            return
        latest_round_id = int(latest["rowid"])

        active = self._connection.execute(
            """
            SELECT MAX(source_round_id) AS source_round_id FROM predictions
            WHERE source_round_id IS NOT NULL
                AND horizon = 1
                AND status IN ('pending', 'needs_confirmation')
            """
        ).fetchone()
        active_source_id = (
            int(active["source_round_id"])
            if active is not None and active["source_round_id"] is not None
            else None
        )
        if (
            active_source_id is not None
            and active_source_id + FORECAST_HORIZONS > latest_round_id
        ):
            source = self._connection.execute(
                "SELECT timestamp FROM ocr_rounds WHERE rowid = ?", (active_source_id,)
            ).fetchone()
            if source is not None:
                history = self._connection.execute(
                    """
                    SELECT multiplier FROM ocr_rounds
                    WHERE rowid <= ? AND accepted = 1 AND multiplier IS NOT NULL
                    ORDER BY rowid DESC LIMIT ?
                    """,
                    (active_source_id, WINDOW_SIZE),
                ).fetchall()
                values = [float(row["multiplier"]) for row in history]
                if len(values) >= MIN_HISTORY:
                    for horizon in range(1, FORECAST_HORIZONS + 1):
                        self._insert_forecast(
                            active_source_id,
                            str(source["timestamp"]),
                            values,
                            horizon,
                        )
            return

        self._connection.execute(
            """
            UPDATE predictions SET status = 'missed'
            WHERE status = 'pending' AND source_round_id IS NOT NULL
                AND horizon = 1
                AND source_round_id + horizon <= ?
            """,
            (latest_round_id,),
        )
        history = self._connection.execute(
            """
            SELECT multiplier FROM ocr_rounds
            WHERE rowid <= ? AND accepted = 1 AND multiplier IS NOT NULL
            ORDER BY rowid DESC LIMIT ?
            """,
            (latest_round_id, WINDOW_SIZE),
        ).fetchall()
        values = [float(row["multiplier"]) for row in history]
        if len(values) < MIN_HISTORY:
            return

        for horizon in range(1, FORECAST_HORIZONS + 1):
            self._insert_forecast(
                latest_round_id,
                str(latest["timestamp"]),
                values,
                horizon,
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
            row_key = prediction["ocr_row_key"]
            if row_key:
                updated_round = self._connection.execute(
                    """
                    UPDATE ocr_rounds
                    SET multiplier = ?, confidence = 1.0, accepted = 1, reason = ''
                    WHERE row_key = ?
                    """,
                    (actual, row_key),
                )
            else:
                updated_round = self._connection.execute(
                    """
                    UPDATE ocr_rounds
                    SET multiplier = ?, confidence = 1.0, accepted = 1, reason = ''
                    WHERE timestamp = ?
                    """,
                    (actual, timestamp),
                )
            if updated_round.rowcount == 0:
                raise ValueError("The associated OCR row could not be found")

            estimate = float(prediction["estimate"])
            signed_log_error = math.log(actual) - math.log(estimate)
            self._connection.execute(
                """
                UPDATE predictions
                SET status = 'scored_manual', actual = ?, observed_actual = ?,
                    absolute_error = ?, absolute_percentage_error = ?,
                    absolute_log_error = ?, signed_log_error = ?,
                    ocr_confidence = 1.0, review_reason = ''
                WHERE id = ?
                """,
                (
                    actual,
                    actual,
                    abs(actual - estimate),
                    100.0 * abs(actual - estimate) / actual,
                    abs(signed_log_error),
                    signed_log_error,
                    prediction_id,
                ),
            )
            self._learn_from_error(
                signed_log_error,
                prediction_id,
                int(prediction["horizon"]),
                str(prediction["model_id"] or "median_online"),
            )
            self._create_forecast_batch()
            self._connection.commit()

    def generate_guess_now(self) -> None:
        with self._lock:
            self.poll_once()
            self._create_forecast_batch()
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
                self._connection.execute(
                    """
                    UPDATE predictions SET status = 'cancelled'
                    WHERE status IN ('pending', 'needs_confirmation')
                        AND source_round_id IS NOT NULL
                    """
                )
                for result in rounds:
                    self._insert_round(result)
                self._set_metadata("last_seen_key", rounds[-1].key)
            else:
                new_results = rounds[keys.index(last_seen) + 1 :]
                for result in new_results:
                    round_id = self._insert_round(result)
                    self._grade_forecasts(result, round_id)
                    self._set_metadata("last_seen_key", result.key)

            self._create_forecast_batch()
            self._connection.commit()

    def state(self) -> dict[str, object]:
        with self._lock:
            recent = self._connection.execute(
                """
                SELECT id, created_at, estimate, baseline, log_correction,
                       source_count, source_latest_timestamp, actual, observed_actual,
                       absolute_error, absolute_percentage_error, absolute_log_error,
                       status, ocr_timestamp,
                       ocr_confidence, review_reason, horizon, interval_low,
                       interval_high, interval_sample_count, model_name, model_id
                FROM predictions WHERE horizon = 1 ORDER BY id DESC LIMIT 20
                """
            ).fetchall()
            latest_batch = self._connection.execute(
                """
                SELECT MAX(source_round_id) AS source_round_id
                FROM predictions WHERE source_round_id IS NOT NULL AND horizon = 1
                """
            ).fetchone()
            source_round_id = (
                int(latest_batch["source_round_id"])
                if latest_batch is not None and latest_batch["source_round_id"] is not None
                else None
            )
            forecasts = (
                self._connection.execute(
                    """
                    SELECT id, created_at, estimate, baseline, log_correction,
                           source_count, source_latest_timestamp, status, actual,
                           observed_actual, absolute_error, absolute_percentage_error,
                           absolute_log_error,
                           ocr_timestamp, ocr_confidence, review_reason, horizon,
                           interval_low, interval_high, interval_sample_count,
                           model_name, model_id
                    FROM predictions WHERE source_round_id = ? AND horizon = 1
                    ORDER BY horizon
                    """,
                    (source_round_id,),
                ).fetchall()
                if source_round_id is not None
                else []
            )
            metrics = self._connection.execute(
                """
                SELECT COUNT(*) AS count, AVG(absolute_error) AS mae,
                       AVG(absolute_percentage_error) AS mape,
                       AVG(absolute_log_error) AS log_mae
                FROM predictions WHERE status IN ('scored', 'scored_manual')
                    AND horizon = 1
                """
            ).fetchone()
            review_count = self._connection.execute(
                """
                SELECT COUNT(*) AS count FROM predictions
                    WHERE status IN ('needs_confirmation', 'unverified') AND horizon = 1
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
            def serialize_prediction(row: sqlite3.Row) -> dict[str, object]:
                return {
                    "id": int(row["id"]),
                    "created_at": row["created_at"],
                    "estimate": round(float(row["estimate"]), 3),
                    "baseline": round(float(row["baseline"]), 3),
                    "log_correction": round(float(row["log_correction"]), 4),
                    "source_count": int(row["source_count"]),
                    "source_latest_timestamp": row["source_latest_timestamp"],
                    "horizon": int(row["horizon"]),
                    "interval_low": (
                        round(float(row["interval_low"]), 3)
                        if row["interval_low"] is not None
                        else None
                    ),
                    "interval_high": (
                        round(float(row["interval_high"]), 3)
                        if row["interval_high"] is not None
                        else None
                    ),
                    "interval_sample_count": int(row["interval_sample_count"]),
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
                    "absolute_percentage_error": (
                        round(float(row["absolute_percentage_error"]), 2)
                        if row["absolute_percentage_error"] is not None
                        else None
                    ),
                    "absolute_log_error": (
                        round(float(row["absolute_log_error"]), 4)
                        if row["absolute_log_error"] is not None
                        else None
                    ),
                    "status": row["status"],
                    "ocr_timestamp": row["ocr_timestamp"],
                    "model_name": row["model_name"],
                    "model_id": row["model_id"],
                }

            forecast_data = [serialize_prediction(row) for row in forecasts]
            primary_forecast = next(
                (item for item in forecast_data if item["horizon"] == 1), None
            )
            current_guess = (
                {
                    "multiplier": primary_forecast["estimate"],
                    "baseline": primary_forecast["baseline"],
                    "log_correction": primary_forecast["log_correction"],
                    "created_at": primary_forecast["created_at"],
                    "source_rounds": primary_forecast["source_count"],
                    "source_latest_timestamp": primary_forecast["source_latest_timestamp"],
                }
                if primary_forecast is not None
                else None
            )

            return {
                "status": (
                    "ready"
                    if any(item["status"] == "pending" for item in forecast_data)
                    else ("waiting_for_ocr" if self._metadata("last_seen_key") is None
                          else "collecting_clean_rounds")
                ),
                "guess": current_guess,
                "forecasts": forecast_data,
                "database_path": str(self.database_path.resolve()),
                "training_report_path": (
                    str(
                        (
                            self.data_dir
                            / "prediction_lab"
                            / "models"
                            / "training_report.json"
                        ).resolve()
                    )
                    if self.forecaster is not None
                    else None
                ),
                "forecast_horizons": FORECAST_HORIZONS,
                "interval_min_scores": MIN_INTERVAL_SCORES,
                "interval_coverage": 0.8,
                "clean_round_count": int(
                    history["count"] - rejected["count"]
                ),
                "ocr_rows_seen": int(history["count"]),
                "rejected_ocr_rows": int(rejected["count"]),
                "predictions_awaiting_review": int(review_count["count"]),
                "latest_clean_timestamp": history["latest_clean_timestamp"],
                "countdown": dict(self._countdown_status),
                "feedback": {
                    "scored_predictions": int(metrics["count"]),
                    "mean_absolute_error": (
                        round(float(metrics["mae"]), 3) if metrics["mae"] is not None else None
                    ),
                    "mean_absolute_percentage_error": (
                        round(float(metrics["mape"]), 2)
                        if metrics["mape"] is not None
                        else None
                    ),
                    "mean_absolute_log_error": (
                        round(float(metrics["log_mae"]), 4)
                        if metrics["log_mae"] is not None
                        else None
                    ),
                    "recent_log_bias_correction": round(
                        self._log_correction(
                            model_id=(
                                self.forecaster.model_id
                                if self.forecaster is not None
                                else "median_online"
                            )
                        ),
                        4,
                    ),
                },
                "method": (
                    "One next-round estimate uses the selected logger-workbook model and "
                    "a correction learned from verified mistakes. "
                    if self.forecaster is not None
                    else "One next-round estimate uses the recent verified-result median "
                    "and a correction learned from verified mistakes; logger-workbook "
                    "models are not loaded."
                ),
                "historical_models": self.forecaster.report
                if self.forecaster is not None
                else None,
                "recent_predictions": [serialize_prediction(row) for row in recent],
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
.table-wrap{overflow-x:auto}.table-wrap table{min-width:760px}
</style></head>
<body><main>
<h1>Crash Prediction Lab</h1>
<p class="warning">Experimental estimates only. Crash outcomes may be random; these are not guaranteed and are not betting advice.</p>
<section class="card"><div class="muted" id="status">Connecting to OCR log…</div>
<div id="countdown-status" class="muted"></div>
<h2>Next round estimate</h2>
<p id="guess-note" class="muted"></p><div class="table-wrap"><table><thead><tr>
<th>Estimate</th><th>Historical 80% error range</th><th>Scored examples</th><th>Status</th>
</tr></thead><tbody id="forecasts"></tbody></table></div>
<p id="storage" class="muted"></p></section>
<section class="card"><button id="sync-button" onclick="generateGuess()">Sync latest OCR results</button>
<span class="muted">Sync checks for new rounds without replacing an active next-round estimate.</span></section>
<section class="card"><h2>Feedback and learning</h2>
<div class="row"><div class="metric"><div class="muted">Scored forecasts</div><strong id="scored">0</strong></div>
<div class="metric"><div class="muted">Mean absolute error</div><strong id="mae">—</strong></div>
<div class="metric"><div class="muted">Mean percentage error</div><strong id="mape">—</strong></div>
<div class="metric"><div class="muted">Mean log error</div><strong id="log-mae">—</strong></div>
<div class="metric"><div class="muted">Test guesses within ±20%</div><strong id="test-accuracy">—</strong></div></div>
<p id="method" class="muted"></p><p id="models" class="muted"></p></section>
<section class="card"><h2>Recent guesses</h2><table><thead><tr>
<th>Time</th><th>Guess</th><th>Historical 80% error range</th><th>OCR result</th><th>Absolute error</th><th>Error ratio</th><th>Status</th><th>Verify OCR</th>
</tr></thead><tbody id="history"></tbody></table></section>
<p class="muted" id="ocr-count"></p>
</main><script>
const text=(id,value)=>{document.getElementById(id).textContent=value};
function cell(row,value){const td=document.createElement('td');td.textContent=value;row.appendChild(td)}
async function refresh(){try{
 const response=await fetch('/api/state',{cache:'no-store'});const d=await response.json();
 text('status',d.status==='ready'?'Guess ready for the next round':d.status==='waiting_for_ocr'?'Waiting for the OCR logger to write rounds_wal.csv':d.predictions_awaiting_review?`${d.predictions_awaiting_review} OCR result(s) need verification`:'Collecting at least five clean OCR rounds');
 text('countdown-status',d.countdown.message+(d.countdown.last_sync_at?` Last countdown sync: ${d.countdown.last_sync_at}.`:'' )+(d.countdown.error?' Check the terminal for the OCR error.':''));
 text('guess-note',d.forecasts.length?`${d.method} Based on ${d.forecasts[0].source_count} clean results. The 80% range describes past errors, not a guarantee.`:'One estimate appears after at least five high-confidence OCR results.');
 text('storage',`Feedback and every scored error are saved locally in ${d.database_path}${d.training_report_path?`; training/test report: ${d.training_report_path}`:''}`);
 const forecastBody=document.getElementById('forecasts');forecastBody.replaceChildren();
 for(const item of d.forecasts){const row=document.createElement('tr');
  cell(row,`${item.estimate.toFixed(2)}x`);
  cell(row,item.interval_low===null?`Not enough history (${item.interval_sample_count}/${d.interval_min_scores})`:`${item.interval_low.toFixed(2)}x–${item.interval_high.toFixed(2)}x`);
  cell(row,`${item.interval_sample_count}`);cell(row,item.status);forecastBody.appendChild(row)}
 text('scored',d.feedback.scored_predictions);
 text('mae',d.feedback.mean_absolute_error===null?'—':`${d.feedback.mean_absolute_error.toFixed(2)}x`);
 text('mape',d.feedback.mean_absolute_percentage_error===null?'—':`${d.feedback.mean_absolute_percentage_error.toFixed(1)}%`);
 text('log-mae',d.feedback.mean_absolute_log_error===null?'—':d.feedback.mean_absolute_log_error.toFixed(4));
 text('test-accuracy',d.historical_models===null?'Not evaluated':`${d.historical_models.test_within_20pct_pct.toFixed(1)}% (${d.historical_models.test_sample_count} test rounds)`);
 text('method',d.method);
 text('models',d.historical_models===null?'No Excel-trained model loaded.':`Selected ${d.historical_models.selected_model}; held-out MAPE ${d.historical_models.test_error_ratio_pct.toFixed(1)}%. ${d.historical_models.selection_reason}`);
 text('ocr-count',`OCR rows: ${d.ocr_rows_seen}; clean: ${d.clean_round_count}; rejected: ${d.rejected_ocr_rows}.`);
 const body=document.getElementById('history');body.replaceChildren();
 for(const item of d.recent_predictions){const row=document.createElement('tr');
  cell(row,item.created_at);cell(row,`${item.estimate.toFixed(2)}x`);
  cell(row,item.interval_low===null?'—':`${item.interval_low.toFixed(2)}x–${item.interval_high.toFixed(2)}x`);
  cell(row,item.actual===null?(item.observed_actual===null?'—':`${item.observed_actual.toFixed(2)}x (OCR)`):`${item.actual.toFixed(2)}x`);
  cell(row,item.absolute_error===null?'—':`${item.absolute_error.toFixed(2)}x`);
  cell(row,item.absolute_percentage_error===null?'—':`${item.absolute_percentage_error.toFixed(1)}%`);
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
async function generateGuess(){try{
 const response=await fetch('/api/guess',{method:'POST'});
 const result=await response.json();if(!response.ok)throw new Error(result.error||'Sync failed');
 await refresh();
 }catch(error){text('status',`Could not sync guess: ${error.message}`)}}
refresh();setInterval(refresh,1000);
</script></body></html>"""


def calibrate_countdown_region(path: Path) -> None:
    import cv2
    import mss
    import numpy as np

    with mss.MSS() as screen:
        monitor = screen.monitors[0]
        screenshot = np.asarray(screen.grab(monitor))
        image = cv2.cvtColor(screenshot, cv2.COLOR_BGRA2BGR)
    window = "Select only the visible 1-5 round countdown; ENTER confirms"
    x, y, width, height = cv2.selectROI(window, image, showCrosshair=True, fromCenter=False)
    cv2.destroyWindow(window)
    if width <= 0 or height <= 0:
        raise RuntimeError("Countdown region calibration was cancelled or empty")

    region = {
        "left": int(monitor["left"] + x),
        "top": int(monitor["top"] + y),
        "width": int(width),
        "height": int(height),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(region, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)
    print(f"Saved countdown OCR region to {path.resolve()}: {region}")


class CountdownWatcher:
    def __init__(self, lab: PredictionLab, region_path: Path) -> None:
        import cv2
        import easyocr
        import mss
        import numpy as np

        payload = json.loads(region_path.read_text(encoding="utf-8"))
        keys = ("left", "top", "width", "height")
        if any(type(payload.get(key)) is not int for key in keys):
            raise ValueError(f"{region_path} must contain integer left, top, width, and height")
        if payload["width"] < 1 or payload["height"] < 1:
            raise ValueError(f"{region_path} contains an empty countdown region")

        self.lab = lab
        self.region = {key: payload[key] for key in keys}
        self.cv2 = cv2
        self.mss = mss
        self.np = np
        self.reader = easyocr.Reader(["en"], gpu=False, verbose=False)
        self.debouncer = CountdownDebouncer()

    def run(self, stop_event: threading.Event) -> None:
        self.lab.set_countdown_status("Countdown OCR active; waiting for a stable digit.")
        try:
            capture = getattr(self.mss, "MSS", None)
            screen = capture() if capture is not None else self.mss.mss()
            with screen:
                while not stop_event.is_set():
                    screenshot = self.np.asarray(screen.grab(self.region))
                    image = self.cv2.cvtColor(screenshot, self.cv2.COLOR_BGRA2GRAY)
                    detections = self.reader.readtext(
                        image,
                        allowlist="12345",
                        detail=1,
                        paragraph=False,
                    )
                    readings: list[tuple[float, int]] = []
                    for _, text, confidence in detections:
                        value = parse_countdown_value(str(text))
                        if value is not None and float(confidence) >= 0.4:
                            readings.append((float(confidence), value))
                    value = max(readings)[1] if readings else None
                    trigger = self.debouncer.update(value, time.monotonic())
                    if trigger is not None:
                        self.lab.generate_guess_now()
                        detected_at = dt.datetime.now().astimezone().isoformat(
                            timespec="milliseconds"
                        )
                        self.lab.set_countdown_status(
                            f"Countdown {trigger} detected; guess synced.",
                            value=trigger,
                            last_sync_at=detected_at,
                        )
                        print(f"[COUNTDOWN] Detected {trigger}; synchronized the next-round guess.")
                    else:
                        self.lab.set_countdown_status(
                            f"Countdown OCR active; latest reading: {value if value is not None else 'none'}.",
                            value=value,
                        )
                    stop_event.wait(0.12)
        except Exception as exc:
            message = f"Countdown OCR stopped: {exc}"
            self.lab.set_countdown_status(message, error=str(exc))
            print(message, file=sys.stderr)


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
            if self.path == "/api/guess":
                lab.generate_guess_now()
                self._send_json(200, {"state": lab.state()})
                return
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
    parser.add_argument(
        "--calibrate-countdown",
        action="store_true",
        help="Select and save the screen region containing the numeric round countdown.",
    )
    return parser


def main(argv: Optional[list[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.calibrate_countdown:
        calibrate_countdown_region(
            args.data_dir / "prediction_lab" / "countdown_roi.json"
        )
        return 0
    if not 1 <= args.port <= 65535:
        raise SystemExit("--port must be between 1 and 65535")
    if not math.isfinite(args.poll_interval) or args.poll_interval <= 0:
        raise SystemExit("--poll-interval must be positive")

    dataset_paths = (
        args.data_dir / "xgboost_dataset.xlsx",
        args.data_dir / "cnn_bilstm_dataset.xlsx",
        args.data_dir / "crash_logger.xlsx",
    )
    existing_dataset_paths = [path for path in dataset_paths if path.is_file()]
    forecaster = None
    if existing_dataset_paths and len(existing_dataset_paths) != len(dataset_paths):
        missing_paths = [str(path) for path in dataset_paths if not path.is_file()]
        raise FileNotFoundError(
            "Prediction Lab requires all logger Excel files when training is enabled; missing: "
            + ", ".join(missing_paths)
        )
    if len(existing_dataset_paths) == len(dataset_paths):
        from training.ocr_dataset_model import train_or_load_forecaster

        forecaster = train_or_load_forecaster(args.data_dir)
        print(
            f"Excel model: {forecaster.selected_model}; "
            f"held-out MAPE {forecaster.report['test_error_ratio_pct']:.1f}% "
            f"({forecaster.report['test_sample_count']} test rounds)."
        )
    else:
        print(
            "Logger Excel datasets are missing; using the local verified-result median "
            "until all three workbooks are available.",
            file=sys.stderr,
        )

    lab = PredictionLab(args.data_dir, forecaster=forecaster)
    lab.poll_once()
    region_path = args.data_dir / "prediction_lab" / "countdown_roi.json"
    countdown_watcher = CountdownWatcher(lab, region_path) if region_path.is_file() else None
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
    countdown_thread = None
    if countdown_watcher is not None:
        countdown_thread = threading.Thread(
            target=countdown_watcher.run,
            args=(stop_event,),
            name="countdown-ocr-watcher",
            daemon=True,
        )
        countdown_thread.start()
    print(f"Prediction Lab: {url}")
    print(f"Watching OCR rounds: {lab.ocr_path.resolve()}")
    if countdown_watcher is None:
        print(
            "Automatic countdown sync is disabled. Calibrate once with "
            "--calibrate-countdown; the manual sync button remains available."
        )
    else:
        print(f"Automatic countdown sync is enabled from {region_path.resolve()}.")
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
        if countdown_thread is not None:
            countdown_thread.join()
        server.server_close()
        lab.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
