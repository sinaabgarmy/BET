import tempfile
import unittest
from pathlib import Path

import numpy as np
from openpyxl import Workbook

from dataset_builder import build_feature_table, load_latest_feature_row
from training.ocr_dataset_model import _metrics


class OcrDatasetModelTests(unittest.TestCase):
    def test_latest_feature_row_has_no_future_target(self):
        rounds = [
            {
                "Timestamp": f"2026-01-01 10:00:{index:02d}",
                "Round #": index,
                "Result Value": 1.0 + index / 10,
                "OCR Conf": 0.99,
                "Cross-Val": "MATCH",
                "Color Check": "OK",
            }
            for index in range(1, 17)
        ]

        feature_names, supervised_rows, _ = build_feature_table(rounds, [])
        _, inference_rows, _ = build_feature_table(rounds, [], include_latest=True)

        self.assertEqual(len(supervised_rows), 15)
        self.assertEqual(len(inference_rows), 16)
        self.assertEqual(inference_rows[-1]["current_mult"], 2.6)
        self.assertNotIn("target_next_mult", inference_rows[-1])
        self.assertNotIn("target_next_mult", feature_names)

    def test_latest_feature_row_can_be_loaded_from_logger_workbook(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = Path(temp_dir) / "crash_logger.xlsx"
            workbook = Workbook()
            rounds = workbook.active
            rounds.title = "Rounds"
            rounds.append(["Timestamp", "Round #", "Result Value", "OCR Conf"])
            for index in range(1, 17):
                rounds.append(
                    [f"2026-01-01 10:00:{index:02d}", index, 1.0 + index / 10, 0.99]
                )
            workbook.create_sheet("Live_Ticks").append(["Timestamp", "Round #"])
            workbook.save(path)
            workbook.close()

            latest = load_latest_feature_row(path)

        self.assertEqual(latest["current_mult"], 2.6)
        self.assertNotIn("target_next_mult", latest)

    def test_percentage_error_metrics_are_explicit(self):
        result = _metrics(np.array([2.0, 4.0]), np.array([1.0, 5.0]))

        self.assertEqual(result["samples"], 2)
        self.assertEqual(result["mae"], 1.0)
        self.assertEqual(result["mape_pct"], 37.5)
        self.assertEqual(result["within_20pct_pct"], 0.0)


if __name__ == "__main__":
    unittest.main()
