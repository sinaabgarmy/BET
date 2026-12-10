import csv
import sqlite3
import tempfile
import unittest
from pathlib import Path

from training.prediction_lab import (
    CountdownDebouncer,
    PredictionLab,
    parse_countdown_value,
    read_ocr_rounds,
)


HEADERS = [
    "Timestamp",
    "Round #",
    "Result",
    "Result Value",
    "Last Live Multiplier",
    "Cross-Val",
    "Bettors",
    "Bet Amount",
    "Chip Color",
    "Expected Color",
    "Color Check",
    "OCR Conf",
    "Profile",
]


def append_round(path: Path, number: int, multiplier: float, confidence: float = 0.9,
                 cross_val: str = "NO_LIVE_REF", color_check: str = "OK") -> None:
    is_new = not path.exists()
    with path.open("a", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        if is_new:
            writer.writerow(HEADERS)
        writer.writerow(
            [
                f"2026-12-09 10:00:{number:02d}.000",
                number,
                f"{multiplier:.2f}x",
                multiplier,
                "",
                cross_val,
                "",
                "",
                "",
                "",
                color_check,
                confidence,
                "test",
            ]
        )


class PredictionLabTests(unittest.TestCase):
    def test_numeric_countdown_parser_and_debouncer(self):
        self.assertEqual(parse_countdown_value(" 5 "), 5)
        self.assertEqual(parse_countdown_value("0"), None)
        self.assertEqual(parse_countdown_value("15"), None)
        self.assertEqual(parse_countdown_value("S"), None)

        debouncer = CountdownDebouncer(stable_reads=2, reset_after_seconds=1.2)
        self.assertIsNone(debouncer.update(5, 1.0))
        self.assertEqual(debouncer.update(5, 1.1), 5)
        self.assertIsNone(debouncer.update(4, 1.2))
        self.assertIsNone(debouncer.update(None, 1.3))
        self.assertIsNone(debouncer.update(None, 2.6))
        self.assertIsNone(debouncer.update(5, 2.7))
        self.assertEqual(debouncer.update(5, 2.8), 5)

    def test_manual_sync_keeps_existing_forecast_batch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            ocr_path = data_dir / "rounds_wal.csv"
            database_path = data_dir / "lab.sqlite3"
            for index, value in enumerate((1.2, 1.4, 1.6, 1.8, 2.0), start=1):
                append_round(ocr_path, index, value)

            lab = PredictionLab(data_dir, database_path)
            try:
                lab.poll_once()
                forecast_ids = [item["id"] for item in lab.state()["forecasts"]]
                lab.generate_guess_now()
                state = lab.state()

                self.assertEqual(
                    [item["id"] for item in state["forecasts"]], forecast_ids
                )
                self.assertEqual(
                    [item["horizon"] for item in state["forecasts"]], [1, 2, 3, 4]
                )
                self.assertFalse(
                    any(item["status"] == "superseded" for item in state["forecasts"])
                )
                self.assertEqual(state["database_path"], str(database_path.resolve()))
            finally:
                lab.close()
            self.assertTrue(database_path.is_file())

    def test_ocr_reader_rejects_low_confidence_and_cross_validation_mismatch(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "rounds_wal.csv"
            append_round(path, 1, 1.5, confidence=0.6)
            append_round(path, 2, 2.0, cross_val="MISMATCH(live=1.8x)")
            append_round(path, 3, 3.0)

            rounds = read_ocr_rounds(path)

        self.assertEqual(len(rounds), 3)
        self.assertEqual([item.accepted for item in rounds], [False, False, True])
        self.assertEqual(rounds[0].reason, "OCR confidence below 0.75")
        self.assertEqual(rounds[1].reason, "live/history mismatch")

    def test_new_result_grades_guess_and_updates_online_calibration(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            ocr_path = data_dir / "rounds_wal.csv"
            database_path = data_dir / "lab.sqlite3"
            for index, value in enumerate((1.2, 1.4, 1.6, 1.8, 2.0, 2.2), start=1):
                append_round(ocr_path, index, value)

            lab = PredictionLab(data_dir, database_path)
            try:
                lab.poll_once()
                before = lab.state()
                self.assertEqual(before["status"], "ready")
                self.assertAlmostEqual(before["guess"]["baseline"], 1.7)
                self.assertEqual(before["feedback"]["scored_predictions"], 0)

                append_round(ocr_path, 7, 3.2)
                lab.poll_once()
                after = lab.state()

                self.assertEqual(after["feedback"]["scored_predictions"], 1)
                self.assertGreater(after["feedback"]["recent_log_bias_correction"], 0)
                scored = next(
                    item
                    for item in after["recent_predictions"]
                    if item["horizon"] == 1 and item["status"] == "scored"
                )
                self.assertEqual(scored["actual"], 3.2)
                self.assertEqual(len(after["forecasts"]), 4)
            finally:
                lab.close()

    def test_uncertain_ocr_result_can_be_confirmed_and_learned(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            ocr_path = data_dir / "rounds_wal.csv"
            database_path = data_dir / "lab.sqlite3"
            for index, value in enumerate((1.1, 1.3, 1.5, 1.7, 1.9), start=1):
                append_round(ocr_path, index, value)

            lab = PredictionLab(data_dir, database_path)
            try:
                lab.poll_once()
                append_round(ocr_path, 6, 8.0, confidence=0.4)
                lab.poll_once()
                before = lab.state()
                review_item = next(
                    item
                    for item in before["recent_predictions"]
                    if item["status"] == "needs_confirmation"
                )
                self.assertEqual(before["feedback"]["scored_predictions"], 0)

                lab.confirm_prediction(review_item["id"], 8.0)
                after = lab.state()

                self.assertEqual(after["feedback"]["scored_predictions"], 1)
                self.assertGreater(after["feedback"]["recent_log_bias_correction"], 0)
                self.assertEqual(
                    next(
                        item
                        for item in after["recent_predictions"]
                        if item["id"] == review_item["id"]
                    )["status"],
                    "scored_manual",
                )
                confirmed_count = lab._connection.execute(
                    "SELECT COUNT(*) FROM ocr_rounds WHERE timestamp = ?",
                    ("2026-12-09 10:00:06.000",),
                ).fetchone()[0]
                self.assertEqual(confirmed_count, 1)
            finally:
                lab.close()

    def test_four_horizons_are_scored_and_learned_independently(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            ocr_path = data_dir / "rounds_wal.csv"
            database_path = data_dir / "lab.sqlite3"
            for index, value in enumerate((1.2, 1.4, 1.6, 1.8, 2.0), start=1):
                append_round(ocr_path, index, value)

            lab = PredictionLab(data_dir, database_path)
            try:
                lab.poll_once()
                initial = lab.state()["forecasts"]
                self.assertEqual([item["horizon"] for item in initial], [1, 2, 3, 4])
                self.assertTrue(all(item["status"] == "pending" for item in initial))
                initial_source = lab._connection.execute(
                    "SELECT MAX(source_round_id) FROM predictions"
                ).fetchone()[0]

                for index, value in enumerate((2.2, 2.4, 2.6, 2.8), start=6):
                    append_round(ocr_path, index, value)
                    lab.poll_once()

                scored = lab._connection.execute(
                    """
                    SELECT horizon, actual, status FROM predictions
                    WHERE source_round_id = ? ORDER BY horizon
                    """,
                    (initial_source,),
                ).fetchall()
                self.assertEqual(
                    [(row["horizon"], row["actual"], row["status"]) for row in scored],
                    [
                        (1, 2.2, "scored"),
                        (2, 2.4, "scored"),
                        (3, 2.6, "scored"),
                        (4, 2.8, "scored"),
                    ],
                )
                self.assertTrue(
                    all(
                        float(lab._metadata(f"log_bias_h{horizon}")) > 0
                        for horizon in range(2, 5)
                    )
                )
                self.assertEqual(
                    [item["horizon"] for item in lab.state()["forecasts"]],
                    [1, 2, 3, 4],
                )
            finally:
                lab.close()

            reopened = PredictionLab(data_dir, database_path)
            try:
                reopened.poll_once()
                self.assertEqual(len(reopened.state()["forecasts"]), 4)
                self.assertEqual(reopened.state()["feedback"]["scored_predictions"], 4)
            finally:
                reopened.close()

    def test_historical_error_ranges_require_enough_scored_forecasts(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            ocr_path = data_dir / "rounds_wal.csv"
            database_path = data_dir / "lab.sqlite3"
            for index, value in enumerate((1.2, 1.4, 1.6, 1.8, 2.0), start=1):
                append_round(ocr_path, index, value)

            lab = PredictionLab(data_dir, database_path)
            try:
                lab.poll_once()
                self.assertTrue(
                    all(item["interval_low"] is None for item in lab.state()["forecasts"])
                )

                for batch in range(10):
                    for offset in range(1, 5):
                        round_number = 5 + batch * 4 + offset
                        append_round(
                            ocr_path,
                            round_number,
                            2.0 + 0.1 * offset,
                        )
                        lab.poll_once()

                forecasts = lab.state()["forecasts"]
                self.assertTrue(
                    all(item["interval_sample_count"] >= 10 for item in forecasts)
                )
                self.assertTrue(
                    all(
                        item["interval_low"] is not None
                        and item["interval_high"] >= item["interval_low"]
                        for item in forecasts
                    )
                )
            finally:
                lab.close()

    def test_existing_database_is_migrated_without_dropping_scored_errors(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            ocr_path = data_dir / "rounds_wal.csv"
            database_path = data_dir / "lab.sqlite3"
            for index, value in enumerate((1.2, 1.4, 1.6, 1.8, 2.0), start=1):
                append_round(ocr_path, index, value)
            ocr_rounds = read_ocr_rounds(ocr_path)

            connection = sqlite3.connect(database_path)
            connection.executescript(
                """
                CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL);
                CREATE TABLE ocr_rounds (
                    row_key TEXT PRIMARY KEY, timestamp TEXT NOT NULL,
                    round_number TEXT NOT NULL, multiplier REAL, confidence REAL,
                    accepted INTEGER NOT NULL, reason TEXT NOT NULL
                );
                CREATE TABLE predictions (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    created_at TEXT NOT NULL, estimate REAL NOT NULL,
                    baseline REAL NOT NULL, log_correction REAL NOT NULL,
                    source_count INTEGER NOT NULL, source_latest_timestamp TEXT NOT NULL,
                    status TEXT NOT NULL, actual REAL, absolute_error REAL,
                    absolute_log_error REAL, signed_log_error REAL,
                    ocr_timestamp TEXT, observed_actual REAL,
                    ocr_confidence REAL, review_reason TEXT
                );
                """
            )
            connection.executemany(
                """
                INSERT INTO ocr_rounds
                    (row_key, timestamp, round_number, multiplier, confidence, accepted, reason)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        item.key,
                        item.timestamp,
                        item.round_number,
                        item.multiplier,
                        item.confidence,
                        int(item.accepted),
                        item.reason,
                    )
                    for item in ocr_rounds
                ],
            )
            connection.execute(
                "INSERT INTO metadata (key, value) VALUES ('last_seen_key', ?)",
                (ocr_rounds[-1].key,),
            )
            connection.execute(
                """
                INSERT INTO predictions
                    (created_at, estimate, baseline, log_correction, source_count,
                     source_latest_timestamp, status, actual, absolute_error,
                     absolute_log_error, signed_log_error, ocr_timestamp)
                VALUES ('2026-12-09', 1.5, 1.5, 0, 5, ?, 'scored', 1.8, 0.3, 0.18, 0.18, ?)
                """,
                (ocr_rounds[-2].timestamp, ocr_rounds[-1].timestamp),
            )
            connection.execute(
                """
                INSERT INTO predictions
                    (created_at, estimate, baseline, log_correction, source_count,
                     source_latest_timestamp, status)
                VALUES ('2026-12-09', 1.6, 1.6, 0, 5, ?, 'pending')
                """,
                (ocr_rounds[-1].timestamp,),
            )
            connection.commit()
            connection.close()

            lab = PredictionLab(data_dir, database_path)
            try:
                lab.poll_once()
                state = lab.state()
                self.assertEqual(len(state["forecasts"]), 4)
                self.assertEqual(state["feedback"]["scored_predictions"], 1)
                self.assertEqual(state["forecasts"][0]["log_correction"], 0.18)
                old_pending = lab._connection.execute(
                    "SELECT status FROM predictions WHERE id = 2"
                ).fetchone()
                self.assertEqual(old_pending["status"], "superseded")
            finally:
                lab.close()


if __name__ == "__main__":
    unittest.main()
