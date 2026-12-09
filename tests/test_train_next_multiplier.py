import csv
import datetime as dt
import tempfile
import unittest
from pathlib import Path

import numpy as np

from training.train_next_multiplier import (
    aggregate_bets,
    assess_forecast_quality,
    build_windows,
    chronological_split,
    fit_feature_scaler,
    _parser,
    load_games,
)


class TrainingDataTests(unittest.TestCase):
    def test_cnn_epoch_ceiling_defaults_to_fifty(self):
        self.assertEqual(_parser().parse_args([]).epochs, 50)

    def test_windows_use_only_completed_rounds_to_predict_the_next(self):
        features = np.array([[10.0], [20.0], [30.0], [40.0], [50.0]])
        multipliers = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
        timestamps = [
            dt.datetime(2020, 1, 1, tzinfo=dt.timezone.utc) + dt.timedelta(seconds=i)
            for i in range(len(multipliers))
        ]

        windows, targets, last_known, target_timestamps = build_windows(
            features, multipliers, timestamps, sequence_length=2
        )

        np.testing.assert_array_equal(windows[0, :, 0], [10.0, 20.0])
        self.assertEqual(targets[0], 3.0)
        self.assertEqual(last_known[0], 2.0)
        self.assertEqual(target_timestamps[0], timestamps[2])
        self.assertEqual(windows.shape, (3, 2, 1))

    def test_chronological_split_has_ordered_nonempty_partitions(self):
        split = chronological_split(100)
        self.assertEqual(split["train"], slice(0, 70))
        self.assertEqual(split["validation"], slice(70, 85))
        self.assertEqual(split["test"], slice(85, 100))

    def test_quality_gate_rejects_models_that_do_not_beat_the_median(self):
        test_metrics = {
            "model": {
                "multiplier": {"mae": 11.0, "r2": -0.01},
                "log1p_multiplier": {"mae": 0.53},
            },
            "baseline_train_median": {
                "multiplier": {"mae": 10.0},
                "log1p_multiplier": {"mae": 0.52},
            },
        }
        now = dt.datetime(2026, 12, 9, tzinfo=dt.timezone.utc)

        result = assess_forecast_quality(
            test_metrics,
            now - dt.timedelta(days=1),
            max_data_age_days=7,
            now=now,
        )

        self.assertFalse(result["eligible"])
        self.assertIn("test_raw_r2_is_not_positive", result["reasons"])
        self.assertIn("source_data_is_stale", assess_forecast_quality(
            {
                "model": {
                    "multiplier": {"mae": 9.0, "r2": 0.1},
                    "log1p_multiplier": {"mae": 0.49},
                },
                "baseline_train_median": {
                    "multiplier": {"mae": 10.0},
                    "log1p_multiplier": {"mae": 0.52},
                },
            },
            now - dt.timedelta(days=8),
            max_data_age_days=7,
            now=now,
        )["reasons"])

    def test_quality_gate_accepts_recent_material_holdout_improvement(self):
        test_metrics = {
            "model": {
                "multiplier": {"mae": 9.0, "r2": 0.1},
                "log1p_multiplier": {"mae": 0.49},
            },
            "baseline_train_median": {
                "multiplier": {"mae": 10.0},
                "log1p_multiplier": {"mae": 0.52},
            },
        }
        now = dt.datetime(2026, 12, 9, tzinfo=dt.timezone.utc)

        result = assess_forecast_quality(
            test_metrics,
            now - dt.timedelta(days=1),
            max_data_age_days=7,
            now=now,
        )

        self.assertTrue(result["eligible"])
        self.assertEqual(result["status"], "eligible")

    def test_scaler_uses_only_training_observations(self):
        features = np.array([[0.0], [1.0], [2.0], [1000.0], [2000.0]])
        scaled, medians, means, _ = fit_feature_scaler(
            features, sequence_length=2, train_sample_count=2
        )
        self.assertEqual(medians[0], 1.0)
        self.assertAlmostEqual(means[0], 1.0)
        self.assertGreater(float(scaled[-1, 0]), 100.0)

    def test_winner_people_are_deduplicated_per_game_without_exporting_ids(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            bets_path = root / "bets.csv"
            rows = [
                ["1", "7", "private-name-a", "win", "2.0"],
                ["1", "7", "private-name-a", "win", "3.0"],
                ["1", "8", "private-name-b", "win", "1.5"],
                ["1", "9", "private-name-c", "lose", "0"],
                ["2", "7", "private-name-a", "win", "2.0"],
                ["99", "100", "private-name-x", "win", "2.0"],
            ]
            with bets_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["game_id", "user_id", "username", "bet_status", "odds"])
                writer.writerows(rows)

            stats, winners, summary = aggregate_bets(
                bets_path, {"1", "2"}, root, progress=False
            )

        self.assertEqual(stats["1"][0], 4)
        self.assertEqual(stats["1"][1], 3)
        self.assertEqual(winners, {"1": 2, "2": 1})
        self.assertEqual(summary["rows_read"], 6)
        self.assertEqual(summary["matched_rows"], 5)
        self.assertEqual(summary["unmatched_game_rows"], 1)
        self.assertNotIn("7", winners)
        self.assertNotIn("private-name-a", str(stats))

    def test_game_rounds_with_tied_timestamps_sort_by_numeric_game_id(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            games_path = Path(temp_dir) / "games.csv"
            timestamp = 1599622213
            with games_path.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(["game_id", "max_rate", "player_count", "bet_count", "timestamp"])
                for game_id in list(range(30, 0, -1)):
                    writer.writerow([game_id, "2.0", "10", "12", timestamp])

            rounds = load_games(games_path)

        self.assertEqual(
            [row["round_id"] for row in rounds[:3]],
            ["1", "2", "3"],
        )


if __name__ == "__main__":
    unittest.main()
