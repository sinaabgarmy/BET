import csv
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

    def test_manual_countdown_sync_replaces_stale_pending_guess(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            data_dir = Path(temp_dir)
            ocr_path = data_dir / "rounds_wal.csv"
            database_path = data_dir / "lab.sqlite3"
            for index, value in enumerate((1.2, 1.4, 1.6, 1.8, 2.0), start=1):
                append_round(ocr_path, index, value)

            lab = PredictionLab(data_dir, database_path)
            try:
                lab.poll_once()
                old_guess = lab.state()["recent_predictions"][0]
                lab.generate_guess_now()
                state = lab.state()

                self.assertGreater(state["recent_predictions"][0]["id"], old_guess["id"])
                self.assertEqual(state["recent_predictions"][1]["status"], "superseded")
                self.assertEqual(state["recent_predictions"][0]["status"], "pending")
            finally:
                lab.close()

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
                self.assertGreater(after["guess"]["multiplier"], after["guess"]["baseline"])
                self.assertEqual(after["recent_predictions"][1]["status"], "scored")
                self.assertEqual(after["recent_predictions"][1]["actual"], 3.2)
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
            finally:
                lab.close()


if __name__ == "__main__":
    unittest.main()
