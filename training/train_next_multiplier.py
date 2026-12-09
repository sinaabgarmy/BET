#!/usr/bin/env python3
"""Prepare and train source-specific next-multiplier XGBoost and CNN-BiLSTM models."""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import os
import sqlite3
import tempfile
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
UTC = dt.timezone.utc
DEFAULT_SEQ_LEN = 14
BET_FEATURE_NAMES = (
    "log_multiplier",
    "log_player_count",
    "log_declared_bet_count",
    "log_observed_bet_rows",
    "log_winning_bet_count",
    "log_unique_winning_users",
    "log_mean_winning_odds",
    "log_max_winning_odds",
    "winning_bet_fraction",
    "winning_user_fraction",
    "bets_rows_present",
    "log_inter_round_seconds",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
)
MULTIPLIER_FEATURE_NAMES = (
    "log_multiplier",
    "log_inter_round_seconds",
    "hour_sin",
    "hour_cos",
    "weekday_sin",
    "weekday_cos",
)


@dataclass
class RoundSeries:
    name: str
    timestamps: list[dt.datetime]
    multipliers: np.ndarray
    features: np.ndarray
    feature_names: list[str]
    provenance: dict[str, Any]


def _require_columns(header: Optional[list[str]], required: set[str], path: Path) -> dict[str, int]:
    if not header:
        raise ValueError(f"{path} is empty or has no CSV header")
    positions = {name.strip(): idx for idx, name in enumerate(header)}
    missing = sorted(required.difference(positions))
    if missing:
        raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
    return positions


def _parse_utc_epoch(value: str, field: str, row_number: int) -> dt.datetime:
    try:
        timestamp = dt.datetime.fromtimestamp(float(value), tz=UTC)
    except (ValueError, OverflowError, OSError) as exc:
        raise ValueError(f"Invalid {field} on row {row_number}: {value!r}") from exc
    if not math.isfinite(timestamp.timestamp()):
        raise ValueError(f"Invalid {field} on row {row_number}: {value!r}")
    return timestamp


def _parse_iso_utc(value: str, field: str, row_number: int) -> dt.datetime:
    try:
        timestamp = dt.datetime.fromisoformat(value.strip().replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError(f"Invalid {field} on row {row_number}: {value!r}") from exc
    if timestamp.tzinfo is None:
        raise ValueError(f"{field} must include a timezone on row {row_number}")
    return timestamp.astimezone(UTC)


def _finite_float(value: str, field: str, row_number: int, minimum: Optional[float] = None) -> float:
    try:
        parsed = float(value)
    except (ValueError, TypeError) as exc:
        raise ValueError(f"Invalid {field} on row {row_number}: {value!r}") from exc
    if not math.isfinite(parsed) or (minimum is not None and parsed < minimum):
        raise ValueError(f"Invalid {field} on row {row_number}: {value!r}")
    return parsed


def _log_count(value: float) -> float:
    return math.log1p(max(0.0, value))


def _clock_features(timestamp: dt.datetime, previous: Optional[dt.datetime]) -> tuple[float, ...]:
    gap = max(0.0, (timestamp - previous).total_seconds()) if previous is not None else 0.0
    hour_angle = 2.0 * math.pi * (timestamp.hour + timestamp.minute / 60.0) / 24.0
    weekday_angle = 2.0 * math.pi * timestamp.weekday() / 7.0
    return (
        math.log1p(gap),
        math.sin(hour_angle),
        math.cos(hour_angle),
        math.sin(weekday_angle),
        math.cos(weekday_angle),
    )


def load_games(path: Path) -> list[dict[str, Any]]:
    """Load only round-level fields; hashes and all bettor identifiers are excluded."""
    rows: list[dict[str, Any]] = []
    seen_ids: set[str] = set()
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        required = {"game_id", "max_rate", "player_count", "bet_count", "timestamp"}
        missing = sorted(required.difference(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
        for row_number, row in enumerate(reader, start=2):
            game_id = (row.get("game_id") or "").strip()
            if not game_id:
                raise ValueError(f"Missing game_id on {path}, row {row_number}")
            if game_id in seen_ids:
                raise ValueError(f"Duplicate game_id {game_id!r} in {path}, row {row_number}")
            seen_ids.add(game_id)
            multiplier = _finite_float(row.get("max_rate", ""), "max_rate", row_number, 1.0)
            player_count = _finite_float(row.get("player_count", ""), "player_count", row_number, 0.0)
            bet_count = _finite_float(row.get("bet_count", ""), "bet_count", row_number, 0.0)
            timestamp = _parse_utc_epoch(row.get("timestamp", ""), "timestamp", row_number)
            rows.append(
                {
                    "round_id": game_id,
                    "timestamp": timestamp,
                    "multiplier": multiplier,
                    "player_count": player_count,
                    "bet_count": bet_count,
                }
            )
    rows.sort(
        key=lambda item: (
            item["timestamp"],
            (0, int(item["round_id"])) if item["round_id"].isdigit() else (1, item["round_id"]),
        )
    )
    if len(rows) < DEFAULT_SEQ_LEN + 10:
        raise ValueError(f"{path} has too few rounds for sequence training: {len(rows)}")
    return rows


def aggregate_bets(
    path: Path,
    known_game_ids: set[str],
    temp_parent: Path,
    progress: bool = True,
) -> tuple[dict[str, list[float]], dict[str, int], dict[str, Any]]:
    """Aggregate bets without retaining usernames or user IDs in output files."""
    stats: dict[str, list[float]] = defaultdict(lambda: [0.0, 0.0, 0.0, 0.0, 0.0])
    summary = {
        "rows_read": 0,
        "matched_rows": 0,
        "unmatched_game_rows": 0,
        "rows_with_missing_user_id": 0,
        "unrecognized_status_rows": 0,
        "unique_winning_user_game_pairs": 0,
    }

    with tempfile.TemporaryDirectory(prefix="bet_user_aggregate_", dir=str(temp_parent)) as tmp:
        db_path = Path(tmp) / "winning_users.sqlite"
        connection = sqlite3.connect(str(db_path))
        connection.execute("PRAGMA journal_mode=OFF")
        connection.execute("PRAGMA synchronous=OFF")
        connection.execute("PRAGMA temp_store=MEMORY")
        connection.execute(
            "CREATE TABLE winning_users ("
            "game_id TEXT NOT NULL, user_digest BLOB NOT NULL, "
            "PRIMARY KEY (game_id, user_digest)) WITHOUT ROWID"
        )
        insert_sql = "INSERT OR IGNORE INTO winning_users (game_id, user_digest) VALUES (?, ?)"
        batch: list[tuple[str, bytes]] = []
        salt = os.urandom(16)

        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream)
            header = next(reader, None)
            positions = _require_columns(header, {"game_id", "user_id", "bet_status", "odds"}, path)
            for row_number, row in enumerate(reader, start=2):
                summary["rows_read"] += 1
                if len(row) <= max(positions.values()):
                    raise ValueError(f"Malformed row in {path}, row {row_number}")
                game_id = row[positions["game_id"]].strip()
                if game_id not in known_game_ids:
                    summary["unmatched_game_rows"] += 1
                    continue
                summary["matched_rows"] += 1
                status = row[positions["bet_status"]].strip().lower()
                values = stats[game_id]
                values[0] += 1.0
                if status not in {"win", "lose"}:
                    summary["unrecognized_status_rows"] += 1
                if status != "win":
                    if summary["rows_read"] % 1_000_000 == 0 and progress:
                        print(f"Processed {summary['rows_read']:,} bet rows...")
                    continue

                values[1] += 1.0
                raw_odds = row[positions["odds"]].strip()
                if raw_odds:
                    odds = _finite_float(raw_odds, "odds", row_number, 0.0)
                    if odds > 0.0:
                        values[2] += odds
                        values[3] = max(values[3], odds)
                        values[4] += 1.0

                user_id = row[positions["user_id"]].strip()
                if not user_id:
                    summary["rows_with_missing_user_id"] += 1
                else:
                    digest = hashlib.blake2b(
                        user_id.encode("utf-8"), key=salt, digest_size=16
                    ).digest()
                    batch.append((game_id, digest))
                    if len(batch) >= 50_000:
                        connection.executemany(insert_sql, batch)
                        batch.clear()

                if summary["rows_read"] % 1_000_000 == 0 and progress:
                    print(f"Processed {summary['rows_read']:,} bet rows...")

        if batch:
            connection.executemany(insert_sql, batch)
        connection.commit()

        winners_by_game = {
            str(game_id): int(count)
            for game_id, count in connection.execute(
                "SELECT game_id, COUNT(*) FROM winning_users GROUP BY game_id"
            )
        }
        summary["unique_winning_user_game_pairs"] = sum(winners_by_game.values())
        connection.close()

    return dict(stats), winners_by_game, summary


def build_games_series(
    rows: list[dict[str, Any]],
    bet_stats: dict[str, list[float]],
    winners_by_game: dict[str, int],
) -> RoundSeries:
    timestamps: list[dt.datetime] = []
    multipliers = np.empty(len(rows), dtype=np.float64)
    features = np.empty((len(rows), len(BET_FEATURE_NAMES)), dtype=np.float64)
    previous: Optional[dt.datetime] = None

    for index, row in enumerate(rows):
        timestamp = row["timestamp"]
        game_id = row["round_id"]
        observed_bets, winning_bets, odds_sum, max_odds, odds_count = bet_stats.get(
            game_id, [0.0, 0.0, 0.0, 0.0, 0.0]
        )
        winner_users = float(winners_by_game.get(game_id, 0))
        player_count = float(row["player_count"])
        declared_bets = float(row["bet_count"])
        mean_odds = odds_sum / odds_count if odds_count else 0.0
        gap_and_clock = _clock_features(timestamp, previous)
        multipliers[index] = row["multiplier"]
        features[index] = (
            math.log1p(row["multiplier"]),
            _log_count(player_count),
            _log_count(declared_bets),
            _log_count(observed_bets),
            _log_count(winning_bets),
            _log_count(winner_users),
            _log_count(mean_odds),
            _log_count(max_odds),
            winning_bets / max(1.0, observed_bets),
            winner_users / max(1.0, player_count),
            1.0 if observed_bets > 0 else 0.0,
            *gap_and_clock,
        )
        timestamps.append(timestamp)
        previous = timestamp

    return RoundSeries(
        name="games",
        timestamps=timestamps,
        multipliers=multipliers,
        features=features,
        feature_names=list(BET_FEATURE_NAMES),
        provenance={"input_rounds": len(rows), "uses_bet_aggregates": True},
    )


def load_external_series(path: Path) -> RoundSeries:
    required = {"timestamp_utc", "multiplier", "source_platform"}
    rows: list[tuple[dt.datetime, float]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        missing = sorted(required.difference(reader.fieldnames or []))
        if missing:
            raise ValueError(f"{path} is missing required columns: {', '.join(missing)}")
        for row_number, row in enumerate(reader, start=2):
            if (row.get("source_platform") or "").strip().lower() != "1xbet":
                raise ValueError(f"Unexpected platform in {path}, row {row_number}")
            timestamp = _parse_iso_utc(row.get("timestamp_utc", ""), "timestamp_utc", row_number)
            multiplier = _finite_float(row.get("multiplier", ""), "multiplier", row_number, 1.0)
            rows.append((timestamp, multiplier))
    rows.sort(key=lambda item: item[0])
    if len(rows) < DEFAULT_SEQ_LEN + 10:
        raise ValueError(f"{path} has too few rounds for sequence training: {len(rows)}")

    timestamps: list[dt.datetime] = []
    multipliers = np.empty(len(rows), dtype=np.float64)
    features = np.empty((len(rows), len(MULTIPLIER_FEATURE_NAMES)), dtype=np.float64)
    previous: Optional[dt.datetime] = None
    for index, (timestamp, multiplier) in enumerate(rows):
        gap_and_clock = _clock_features(timestamp, previous)
        timestamps.append(timestamp)
        multipliers[index] = multiplier
        features[index] = (math.log1p(multiplier), *gap_and_clock)
        previous = timestamp

    return RoundSeries(
        name="aviator_1xbet",
        timestamps=timestamps,
        multipliers=multipliers,
        features=features,
        feature_names=list(MULTIPLIER_FEATURE_NAMES),
        provenance={"input_rounds": len(rows), "uses_bet_aggregates": False},
    )


def chronological_split(n_samples: int) -> dict[str, slice]:
    if n_samples < 10:
        raise ValueError(f"Need at least 10 supervised samples, got {n_samples}")
    train_end = int(n_samples * 0.70)
    val_end = train_end + int(n_samples * 0.15)
    if train_end < 1 or val_end <= train_end or val_end >= n_samples:
        raise ValueError(f"Cannot make chronological train/val/test splits for {n_samples} samples")
    return {
        "train": slice(0, train_end),
        "validation": slice(train_end, val_end),
        "test": slice(val_end, n_samples),
    }


def build_windows(
    features: np.ndarray,
    multipliers: np.ndarray,
    timestamps: list[dt.datetime],
    sequence_length: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[dt.datetime]]:
    """Window completed rounds to predict the following round; target never enters input."""
    if sequence_length < 2:
        raise ValueError("sequence_length must be at least 2")
    if len(features) != len(multipliers) or len(timestamps) != len(multipliers):
        raise ValueError("Feature, multiplier, and timestamp row counts must match")
    if len(multipliers) <= sequence_length:
        raise ValueError("Not enough rounds to form a next-round training sample")
    windows = np.lib.stride_tricks.sliding_window_view(
        features, window_shape=sequence_length, axis=0
    ).transpose(0, 2, 1)[:-1]
    targets = multipliers[sequence_length:]
    last_known = multipliers[sequence_length - 1 : -1]
    target_timestamps = timestamps[sequence_length:]
    if len(windows) != len(targets):
        raise RuntimeError("Internal sequence/target alignment error")
    return windows, targets, last_known, target_timestamps


def fit_feature_scaler(
    features: np.ndarray,
    sequence_length: int,
    train_sample_count: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Fit median imputation and standardization on input rows used by train windows only."""
    fit_end = train_sample_count + sequence_length - 1
    fit_values = np.asarray(features[:fit_end], dtype=np.float64)
    if not len(fit_values):
        raise ValueError("No training feature rows available for scaler fitting")
    medians = np.zeros(fit_values.shape[1], dtype=np.float64)
    for column in range(fit_values.shape[1]):
        valid = fit_values[np.isfinite(fit_values[:, column]), column]
        medians[column] = float(np.median(valid)) if len(valid) else 0.0
    filled = np.where(np.isfinite(features), features, medians)
    fit_filled = filled[:fit_end]
    means = np.mean(fit_filled, axis=0)
    stds = np.std(fit_filled, axis=0)
    stds = np.where(stds < 1e-8, 1.0, stds)
    scaled = ((filled - means) / stds).astype(np.float32)
    if not np.all(np.isfinite(scaled)):
        raise ValueError("Feature preprocessing produced non-finite values")
    return scaled, medians, means, stds


def write_round_features(series: RoundSeries, sequence_length: int, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / f"{series.name}_round_features.csv"
    temporary = destination.with_suffix(".csv.tmp")
    headers = [
        "round_index",
        "timestamp_utc",
        "multiplier",
        *series.feature_names,
        "target_next_timestamp_utc",
        "target_next_multiplier",
        "usable_as_sequence_end",
    ]
    with temporary.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(headers)
        for index, timestamp in enumerate(series.timestamps):
            has_target = index + 1 < len(series.timestamps)
            usable = index >= sequence_length - 1 and has_target
            row: list[Any] = [
                index + 1,
                timestamp.isoformat(timespec="microseconds").replace("+00:00", "Z"),
                format(float(series.multipliers[index]), ".12g"),
            ]
            row.extend(
                "" if not math.isfinite(float(value)) else format(float(value), ".12g")
                for value in series.features[index]
            )
            row.extend(
                [
                    series.timestamps[index + 1].isoformat(timespec="microseconds").replace("+00:00", "Z")
                    if has_target
                    else "",
                    format(float(series.multipliers[index + 1]), ".12g") if has_target else "",
                    int(usable),
                ]
            )
            writer.writerow(row)
    os.replace(temporary, destination)
    return destination


def _flatten_windows(windows: np.ndarray) -> np.ndarray:
    return np.ascontiguousarray(windows.reshape(len(windows), -1), dtype=np.float32)


def _metric_values(actual: np.ndarray, predicted: np.ndarray) -> dict[str, Optional[float]]:
    error = predicted - actual
    mse = float(np.mean(error**2))
    denominator = float(np.sum((actual - np.mean(actual)) ** 2))
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": math.sqrt(mse),
        "r2": 1.0 - float(np.sum(error**2)) / denominator if denominator > 0 else None,
    }


def evaluate_predictions(
    actual: np.ndarray,
    predicted_log: np.ndarray,
    last_known: np.ndarray,
    train_median: float,
    train_max: float,
) -> dict[str, Any]:
    upper_log = math.log1p(max(1.0, train_max))
    predicted_log = np.clip(np.asarray(predicted_log, dtype=np.float64), 0.0, upper_log)
    predicted = np.expm1(predicted_log)
    actual_log = np.log1p(actual)
    return {
        "model": {
            "multiplier": _metric_values(actual, predicted),
            "log1p_multiplier": _metric_values(actual_log, predicted_log),
        },
        "baseline_train_median": {
            "multiplier": _metric_values(actual, np.full_like(actual, train_median)),
            "log1p_multiplier": _metric_values(
                actual_log, np.full_like(actual_log, math.log1p(train_median))
            ),
        },
        "baseline_last_completed_multiplier": {
            "multiplier": _metric_values(actual, last_known),
            "log1p_multiplier": _metric_values(actual_log, np.log1p(last_known)),
        },
    }


def assess_forecast_quality(
    test_metrics: dict[str, Any],
    latest_timestamp: dt.datetime,
    max_data_age_days: float,
    now: Optional[dt.datetime] = None,
) -> dict[str, Any]:
    """Require material holdout gains over the median baseline and recent source data."""
    reference_time = now or dt.datetime.now(UTC)
    age_days = (reference_time - latest_timestamp).total_seconds() / 86400.0
    model_raw = test_metrics["model"]["multiplier"]
    baseline_raw = test_metrics["baseline_train_median"]["multiplier"]
    model_log = test_metrics["model"]["log1p_multiplier"]
    baseline_log = test_metrics["baseline_train_median"]["log1p_multiplier"]
    raw_improvement = (
        (baseline_raw["mae"] - model_raw["mae"]) / baseline_raw["mae"]
        if baseline_raw["mae"] > 0
        else 0.0
    )
    log_improvement = (
        (baseline_log["mae"] - model_log["mae"]) / baseline_log["mae"]
        if baseline_log["mae"] > 0
        else 0.0
    )
    reasons: list[str] = []
    if raw_improvement < 0.01:
        reasons.append("test_raw_mae_is_not_at_least_1_percent_better_than_median_baseline")
    if log_improvement < 0.01:
        reasons.append("test_log_mae_is_not_at_least_1_percent_better_than_median_baseline")
    if model_raw["r2"] is None or model_raw["r2"] <= 0.0:
        reasons.append("test_raw_r2_is_not_positive")
    if age_days < 0:
        reasons.append("latest_source_timestamp_is_in_the_future")
    elif age_days > max_data_age_days:
        reasons.append("source_data_is_stale")
    return {
        "eligible": not reasons,
        "status": "eligible" if not reasons else "not_eligible",
        "source_data_age_days": round(age_days, 2),
        "max_data_age_days": max_data_age_days,
        "raw_mae_improvement_over_median": round(raw_improvement, 6),
        "log_mae_improvement_over_median": round(log_improvement, 6),
        "minimum_required_mae_improvement": 0.01,
        "reasons": reasons,
    }


def _feature_names_for_windows(feature_names: list[str], sequence_length: int) -> list[str]:
    return [
        f"{name}_lag_{sequence_length - timestep - 1}"
        for timestep in range(sequence_length)
        for name in feature_names
    ]


def _train_xgboost(
    windows: np.ndarray,
    targets: np.ndarray,
    last_known: np.ndarray,
    split: dict[str, slice],
    feature_names: list[str],
    sequence_length: int,
    output_path: Path,
    threads: int,
    num_boost_round: int,
) -> dict[str, Any]:
    try:
        import xgboost as xgb
    except ImportError as exc:
        raise RuntimeError("XGBoost is required; install with: pip install -r requirements-training.txt") from exc

    matrices = {key: _flatten_windows(windows[value]) for key, value in split.items()}
    labels = np.log1p(targets).astype(np.float32)
    flat_names = _feature_names_for_windows(feature_names, sequence_length)
    dtrain = xgb.DMatrix(matrices["train"], label=labels[split["train"]], feature_names=flat_names)
    dval = xgb.DMatrix(matrices["validation"], label=labels[split["validation"]], feature_names=flat_names)
    dtest = xgb.DMatrix(matrices["test"], label=labels[split["test"]], feature_names=flat_names)
    params = {
        "objective": "reg:squarederror",
        "eval_metric": "rmse",
        "tree_method": "hist",
        "max_depth": 6,
        "eta": 0.03,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "min_child_weight": 8,
        "lambda": 5.0,
        "nthread": threads,
        "seed": 42,
    }
    evaluation_model = xgb.train(
        params,
        dtrain,
        num_boost_round=num_boost_round,
        evals=[(dval, "validation")],
        early_stopping_rounds=max(3, min(35, num_boost_round // 10)),
        verbose_eval=50,
    )
    best_iteration = int(getattr(evaluation_model, "best_iteration", num_boost_round - 1))
    test_prediction = evaluation_model.predict(
        dtest, iteration_range=(0, best_iteration + 1)
    )
    train_targets = targets[split["train"]]
    best_score = getattr(evaluation_model, "best_score", None)
    if best_score is not None and not math.isfinite(float(best_score)):
        best_score = None
    report = {
        "best_iteration": best_iteration,
        "validation_best_log_rmse": float(best_score) if best_score is not None else None,
        "test_metrics": evaluate_predictions(
            targets[split["test"]],
            test_prediction,
            last_known[split["test"]],
            float(np.median(train_targets)),
            float(np.max(train_targets)),
        ),
        "top_gain_features": sorted(
            evaluation_model.get_score(importance_type="gain").items(),
            key=lambda item: item[1],
            reverse=True,
        )[:20],
    }

    all_matrix = _flatten_windows(windows)
    dall = xgb.DMatrix(all_matrix, label=labels, feature_names=flat_names)
    final_model = xgb.train(params, dall, num_boost_round=best_iteration + 1)
    final_model.save_model(str(output_path))
    latest = xgb.DMatrix(all_matrix[-1:].copy(), feature_names=flat_names)
    report["next_multiplier_prediction"] = float(
        np.expm1(
            np.clip(
                final_model.predict(latest),
                0.0,
                math.log1p(float(np.max(targets))),
            )[0]
        )
    )
    report["final_fit_samples"] = int(len(targets))
    return report


def _build_cnn_bilstm(input_features: int):
    from torch import nn

    class CNNBiLSTM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.convolution = nn.Sequential(
                nn.Conv1d(input_features, 32, kernel_size=3, padding=1),
                nn.ReLU(),
                nn.Conv1d(32, 32, kernel_size=3, padding=1),
                nn.ReLU(),
            )
            self.recurrent = nn.LSTM(
                input_size=32,
                hidden_size=64,
                batch_first=True,
                bidirectional=True,
            )
            self.head = nn.Sequential(
                nn.LayerNorm(128),
                nn.Dropout(0.2),
                nn.Linear(128, 64),
                nn.ReLU(),
                nn.Linear(64, 1),
            )

        def forward(self, values):
            values = self.convolution(values.transpose(1, 2)).transpose(1, 2)
            values, _ = self.recurrent(values)
            return self.head(values[:, -1, :]).squeeze(-1)

    return CNNBiLSTM()


class _SequenceDataset:
    def __new__(cls, scaled_features: np.ndarray, targets_log: np.ndarray, indices: np.ndarray, sequence_length: int):
        import torch
        from torch.utils.data import Dataset

        class DatasetImpl(Dataset):
            def __init__(self) -> None:
                self.features = torch.from_numpy(np.ascontiguousarray(scaled_features, dtype=np.float32))
                self.targets = torch.from_numpy(np.asarray(targets_log, dtype=np.float32))
                self.indices = np.asarray(indices, dtype=np.int64)
                self.sequence_length = sequence_length

            def __len__(self) -> int:
                return len(self.indices)

            def __getitem__(self, item: int):
                start = int(self.indices[item])
                return self.features[start : start + self.sequence_length], self.targets[start]

        return DatasetImpl()


def _predict_cnn(model, dataset, batch_size: int, device) -> np.ndarray:
    import torch
    from torch.utils.data import DataLoader

    loader = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    predictions: list[np.ndarray] = []
    model.eval()
    with torch.no_grad():
        for features, _ in loader:
            output = model(features.to(device))
            predictions.append(output.detach().cpu().numpy())
    return np.concatenate(predictions) if predictions else np.empty((0,), dtype=np.float32)


def _fit_cnn_epoch(model, loader, optimizer, loss_fn, device) -> float:
    import torch

    model.train()
    total_loss = 0.0
    total_samples = 0
    for features, target in loader:
        features = features.to(device)
        target = target.to(device)
        optimizer.zero_grad(set_to_none=True)
        prediction = model(features)
        loss = loss_fn(prediction, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()
        batch_size = len(target)
        total_loss += float(loss.detach().item()) * batch_size
        total_samples += batch_size
    return total_loss / max(1, total_samples)


def _train_cnn_bilstm(
    scaled_features: np.ndarray,
    targets: np.ndarray,
    last_known: np.ndarray,
    split: dict[str, slice],
    sequence_length: int,
    feature_names: list[str],
    output_path: Path,
    batch_size: int,
    epochs: int,
    patience: int,
    seed: int,
) -> dict[str, Any]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    target_log = np.log1p(targets).astype(np.float32)
    train_indices = np.arange(split["train"].start, split["train"].stop)
    val_indices = np.arange(split["validation"].start, split["validation"].stop)
    test_indices = np.arange(split["test"].start, split["test"].stop)
    train_data = _SequenceDataset(scaled_features, target_log, train_indices, sequence_length)
    val_data = _SequenceDataset(scaled_features, target_log, val_indices, sequence_length)
    test_data = _SequenceDataset(scaled_features, target_log, test_indices, sequence_length)
    generator = torch.Generator()
    generator.manual_seed(seed)
    train_loader = DataLoader(
        train_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=generator,
    )
    val_loader = DataLoader(val_data, batch_size=batch_size, shuffle=False, num_workers=0)
    model = _build_cnn_bilstm(scaled_features.shape[1]).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, weight_decay=1e-4)
    loss_fn = nn.HuberLoss(delta=1.0)
    best_state: Optional[dict[str, Any]] = None
    best_val_loss = float("inf")
    best_epoch = 0
    stale_epochs = 0
    history: list[dict[str, float]] = []

    for epoch in range(1, epochs + 1):
        train_loss = _fit_cnn_epoch(model, train_loader, optimizer, loss_fn, device)
        model.eval()
        val_total = 0.0
        val_samples = 0
        with torch.no_grad():
            for features, target in val_loader:
                features = features.to(device)
                target = target.to(device)
                loss = loss_fn(model(features), target)
                val_total += float(loss.item()) * len(target)
                val_samples += len(target)
        val_loss = val_total / max(1, val_samples)
        history.append({"epoch": epoch, "train_huber_loss": train_loss, "validation_huber_loss": val_loss})
        print(f"  CNN-BiLSTM epoch {epoch}/{epochs}: train={train_loss:.5f} val={val_loss:.5f}")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = {
                key: value.detach().cpu().clone()
                for key, value in model.state_dict().items()
            }
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= patience:
                break

    if best_state is None:
        raise RuntimeError("CNN-BiLSTM training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    test_prediction = _predict_cnn(model, test_data, batch_size, device)
    report = {
        "best_epoch": best_epoch,
        "best_validation_huber_loss": best_val_loss,
        "history": history,
        "test_metrics": evaluate_predictions(
            targets[split["test"]],
            test_prediction,
            last_known[split["test"]],
            float(np.median(targets[split["train"]])),
            float(np.max(targets[split["train"]])),
        ),
        "device": str(device),
    }

    final_model = _build_cnn_bilstm(scaled_features.shape[1]).to(device)
    final_optimizer = torch.optim.AdamW(final_model.parameters(), lr=1e-3, weight_decay=1e-4)
    all_indices = np.arange(len(targets))
    all_data = _SequenceDataset(scaled_features, target_log, all_indices, sequence_length)
    all_generator = torch.Generator()
    all_generator.manual_seed(seed)
    all_loader = DataLoader(
        all_data,
        batch_size=batch_size,
        shuffle=True,
        num_workers=0,
        generator=all_generator,
    )
    for epoch in range(best_epoch):
        loss = _fit_cnn_epoch(final_model, all_loader, final_optimizer, loss_fn, device)
        print(f"  CNN-BiLSTM final fit {epoch + 1}/{best_epoch}: loss={loss:.5f}")

    final_model.eval()
    with torch.no_grad():
        latest = torch.from_numpy(
            scaled_features[-sequence_length:].copy()
        ).unsqueeze(0).to(device)
        latest_log = float(final_model(latest).detach().cpu().item())
    latest_log = float(np.clip(latest_log, 0.0, math.log1p(float(np.max(targets)))))
    report["next_multiplier_prediction"] = float(np.expm1(latest_log))
    report["final_fit_samples"] = int(len(targets))
    report["final_fit_epochs"] = best_epoch
    torch.save(
        {
            "state_dict": {key: value.detach().cpu() for key, value in final_model.state_dict().items()},
            "input_features": int(scaled_features.shape[1]),
            "sequence_length": sequence_length,
            "feature_names": feature_names,
        },
        output_path,
    )
    return report


def _display_path(path: Path) -> str:
    try:
        return str(path.resolve().relative_to(ROOT))
    except ValueError:
        return str(path.resolve())


def _write_json_atomic(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def train_source(
    series: RoundSeries,
    sequence_length: int,
    prepared_dir: Path,
    model_dir: Path,
    args: argparse.Namespace,
) -> tuple[dict[str, Any], dict[str, Any]]:
    windows, targets, last_known, target_timestamps = build_windows(
        series.features, series.multipliers, series.timestamps, sequence_length
    )
    split = chronological_split(len(targets))
    scaled, medians, means, stds = fit_feature_scaler(
        series.features, sequence_length, split["train"].stop
    )
    scaled_windows, scaled_targets, scaled_last, _ = build_windows(
        scaled, series.multipliers, series.timestamps, sequence_length
    )
    if len(scaled_windows) != len(windows):
        raise RuntimeError("Scaler changed training row alignment")

    prepared_path = write_round_features(series, sequence_length, prepared_dir)
    scaler_record = {
        "sequence_length": sequence_length,
        "feature_names": series.feature_names,
        "train_median": medians.tolist(),
        "train_mean": means.tolist(),
        "train_std": stds.tolist(),
        "fit_on_input_rounds": int(split["train"].stop + sequence_length - 1),
    }
    _write_json_atomic(model_dir / f"{series.name}_scaler.json", scaler_record)

    xgb_path = model_dir / f"xgboost_{series.name}.json"
    cnn_path = model_dir / f"cnn_bilstm_{series.name}.pt"
    print(f"[{series.name}] Training XGBoost on {len(targets):,} supervised samples...")
    xgb_report = _train_xgboost(
        scaled_windows,
        scaled_targets,
        scaled_last,
        split,
        series.feature_names,
        sequence_length,
        xgb_path,
        args.threads,
        args.xgb_rounds,
    )
    print(f"[{series.name}] Training CNN-BiLSTM...")
    cnn_report = _train_cnn_bilstm(
        scaled,
        targets,
        last_known,
        split,
        sequence_length,
        series.feature_names,
        cnn_path,
        args.batch_size,
        args.epochs,
        args.patience,
        args.seed,
    )

    latest_timestamp = series.timestamps[-1]
    reference_time = dt.datetime.now(UTC)
    for model_report in (xgb_report, cnn_report):
        raw_estimate = model_report.pop("next_multiplier_prediction")
        quality = assess_forecast_quality(
            model_report["test_metrics"],
            latest_timestamp,
            args.max_data_age_days,
            reference_time,
        )
        model_report["forecast_quality"] = quality
        model_report["next_multiplier_prediction"] = raw_estimate if quality["eligible"] else None

    sample_counts = {
        name: int(section.stop - section.start)
        for name, section in split.items()
    }
    report = {
        "rounds": len(series.multipliers),
        "supervised_samples": len(targets),
        "target_range_utc": [
            target_timestamps[0].isoformat(timespec="seconds").replace("+00:00", "Z"),
            target_timestamps[-1].isoformat(timespec="seconds").replace("+00:00", "Z"),
        ],
        "split_samples": sample_counts,
        "feature_names": series.feature_names,
        "prepared_round_features_csv": _display_path(prepared_path),
        "models": {
            "xgboost": {
                "path": _display_path(xgb_path),
                **xgb_report,
            },
            "cnn_bilstm": {
                "path": _display_path(cnn_path),
                **cnn_report,
            },
        },
        "provenance": series.provenance,
    }
    latest_time = series.timestamps[-1].isoformat(timespec="seconds").replace("+00:00", "Z")
    predictions = {
        "source": series.name,
        "latest_completed_round_utc": latest_time,
        "observed_rounds": len(series.multipliers),
        "prediction_status": (
            "eligible"
            if xgb_report["forecast_quality"]["eligible"]
            or cnn_report["forecast_quality"]["eligible"]
            else "not_eligible"
        ),
        "predictions": {
            "xgboost_multiplier": xgb_report["next_multiplier_prediction"],
            "cnn_bilstm_multiplier": cnn_report["next_multiplier_prediction"],
        },
        "model_quality": {
            "xgboost": xgb_report["forecast_quality"],
            "cnn_bilstm": cnn_report["forecast_quality"],
        },
        "warning": "Point estimates are withheld unless a model materially beats the median baseline on chronological holdout data and the source data is recent.",
    }
    return report, predictions


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Build leak-free chronological datasets and train XGBoost and CNN-BiLSTM next-multiplier models."
    )
    parser.add_argument("--games", type=Path, default=ROOT / "data" / "games.csv")
    parser.add_argument("--bets", type=Path, default=ROOT / "data" / "bets.csv")
    parser.add_argument(
        "--external",
        type=Path,
        default=ROOT / "data" / "external" / "aviator_1xbet_multipliers.csv",
    )
    parser.add_argument("--output-dir", type=Path, default=ROOT / "models" / "next_multiplier")
    parser.add_argument("--prepared-dir", type=Path, default=ROOT / "data" / "training")
    parser.add_argument("--sequence-length", type=int, default=DEFAULT_SEQ_LEN)
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--patience", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--xgb-rounds", type=int, default=400)
    parser.add_argument("--threads", type=int, default=max(1, min(8, os.cpu_count() or 1)))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-data-age-days", type=float, default=7.0)
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _parser().parse_args(argv)
    if args.sequence_length < 2:
        raise SystemExit("--sequence-length must be at least 2")
    if (
        args.epochs < 1
        or args.patience < 1
        or args.batch_size < 1
        or args.threads < 1
        or args.xgb_rounds < 1
        or not math.isfinite(args.max_data_age_days)
        or args.max_data_age_days < 0
    ):
        raise SystemExit("Training counts and threads must be positive; max data age cannot be negative")
    for source_path in (args.games, args.bets, args.external):
        if not source_path.is_file():
            raise FileNotFoundError(f"Required source file not found: {source_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.prepared_dir.mkdir(parents=True, exist_ok=True)
    started = time.time()
    print(f"Loading game rounds from {args.games}...")
    game_rows = load_games(args.games)
    game_ids = {row["round_id"] for row in game_rows}
    print(f"Loaded {len(game_rows):,} game rounds. Aggregating the large bets file...")
    bet_stats, winners_by_game, bet_summary = aggregate_bets(
        args.bets, game_ids, args.output_dir
    )
    game_series = build_games_series(game_rows, bet_stats, winners_by_game)
    game_series.provenance.update(
        {
            "games_csv": str(args.games.resolve()),
            "bets_csv": str(args.bets.resolve()),
            "bet_aggregation": bet_summary,
            "cashout_people_proxy": "distinct user_id values with bet_status=win; raw IDs and usernames are not exported",
        }
    )

    print(f"Loading external multiplier rounds from {args.external}...")
    external_series = load_external_series(args.external)
    external_series.provenance.update(
        {
            "external_csv": str(args.external.resolve()),
            "source_metadata": str((args.external.parent / "source_metadata.json").resolve()),
            "note": "This source has no bettor or cashout fields and is trained separately.",
        }
    )

    source_reports: dict[str, Any] = {}
    predictions: dict[str, Any] = {}
    for series in (game_series, external_series):
        print(f"[{series.name}] Preparing {len(series.multipliers):,} rounds...")
        report, prediction = train_source(
            series, args.sequence_length, args.prepared_dir, args.output_dir, args
        )
        source_reports[series.name] = report
        predictions[series.name] = prediction

    total_declared = sum(float(row["bet_count"]) for row in game_rows)
    total_observed = sum(values[0] for values in bet_stats.values())
    quality = {
        "game_rows": len(game_rows),
        "external_multiplier_rows": len(external_series.multipliers),
        "bet_rows_read": bet_summary["rows_read"],
        "matched_bet_rows": bet_summary["matched_rows"],
        "unmatched_bet_rows": bet_summary["unmatched_game_rows"],
        "declared_game_bet_count_sum": int(total_declared),
        "observed_bet_rows_sum": int(total_observed),
        "unique_winning_user_game_pairs": bet_summary["unique_winning_user_game_pairs"],
        "ocr_logger_clean_rounds_excluded": 42,
        "ocr_exclusion_reason": "Only 42 cleaned rounds are available; too few for a meaningful chronological model evaluation.",
    }
    report = {
        "generated_at_utc": dt.datetime.now(UTC).isoformat(timespec="seconds"),
        "goal": "Predict the next completed-round multiplier using only completed prior-round observations.",
        "target": "log1p(next_multiplier), converted back to multiplier for reported metrics and estimates.",
        "sequence_length": args.sequence_length,
        "split_policy": "Chronological 70% train, 15% validation, 15% test per source; no random shuffling across time.",
        "training_config": {
            "cnn_epochs_max": args.epochs,
            "cnn_early_stopping_patience": args.patience,
            "cnn_batch_size": args.batch_size,
            "xgboost_rounds_max": args.xgb_rounds,
            "threads": args.threads,
            "seed": args.seed,
            "max_data_age_days_for_forecast": args.max_data_age_days,
        },
        "prediction_gate": (
            "A point estimate is emitted only if chronological test raw MAE and log-MAE "
            "each improve by at least 1% over the training-median baseline, raw R2 is positive, "
            "and the latest source round is within max_data_age_days."
        ),
        "data_quality": quality,
        "sources": source_reports,
        "caveats": [
            "The 2020 games.csv data and 2026 1XBET Aviator data are separate game/platform sources and are trained as separate models.",
            "The game-level monetary amount fields are excluded because their currency units are mixed or unspecified.",
            "bet_status=win is treated as a successful cashout proxy; unique winning user IDs are counted per game, but no operator-side semantics were provided.",
            "The small OCR logger dataset is excluded from training to avoid overfitting.",
            "Historical predictive performance does not establish that outcomes are predictable or that a model can improve betting results.",
        ],
        "elapsed_seconds": round(time.time() - started, 2),
    }
    _write_json_atomic(args.output_dir / "training_report.json", report)
    _write_json_atomic(args.output_dir / "latest_predictions.json", predictions)
    print(json.dumps({"report": str(args.output_dir / "training_report.json"), "predictions": predictions, "data_quality": quality}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
