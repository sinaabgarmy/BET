"""Train and evaluate the Prediction Lab from Crash_Screen_Logger workbooks."""

from __future__ import annotations

import copy
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
from openpyxl import load_workbook

from dataset_builder import _load_workbook_rows, build_feature_table, load_cnn_bilstm_xlsx
from training.train_next_multiplier import _build_cnn_bilstm


TARGET_COLUMNS = {
    "target_next_mult",
    "target_next_log_mult",
    "target_next_above_2x",
    "target_next_color_class",
}
MAX_CNN_EPOCHS = 50
CNN_PATIENCE = 8
CNN_BATCH_SIZE = 16
TRAINING_REPORT_VERSION = 1


def _file_fingerprint(paths: list[Path]) -> str:
    digest = hashlib.sha256()
    for path in paths:
        digest.update(path.name.encode("utf-8"))
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(block)
    return digest.hexdigest()


def _read_xgb_splits(path: Path) -> tuple[list[str], dict[str, np.ndarray], dict[str, np.ndarray]]:
    workbook = load_workbook(path, data_only=True, read_only=True)
    feature_names: list[str] | None = None
    features: dict[str, np.ndarray] = {}
    targets: dict[str, np.ndarray] = {}
    excluded = TARGET_COLUMNS | {"round_index", "round_number", "split"}
    for split in ("Train", "Val", "Test"):
        if split not in workbook.sheetnames:
            raise ValueError(f"{path} is missing the {split} split sheet")
        rows = workbook[split].iter_rows(values_only=True)
        try:
            headers = [str(value) for value in next(rows)]
        except StopIteration as exc:
            raise ValueError(f"{path} has an empty {split} split") from exc
        if "target_next_mult" not in headers:
            raise ValueError(f"{path} {split} sheet is missing target_next_mult")
        split_features = [name for name in headers if name not in excluded]
        if feature_names is None:
            feature_names = split_features
        elif split_features != feature_names:
            raise ValueError(f"{path} feature columns differ between dataset splits")

        target_index = headers.index("target_next_mult")
        feature_indices = [headers.index(name) for name in feature_names]
        split_rows = list(rows)
        if not split_rows:
            raise ValueError(f"{path} has no rows in its {split} split")
        features[split.lower()] = np.asarray(
            [
                [
                    float(row[index]) if row[index] is not None else np.nan
                    for index in feature_indices
                ]
                for row in split_rows
            ],
            dtype=np.float32,
        )
        targets[split.lower()] = np.asarray(
            [float(row[target_index]) for row in split_rows], dtype=np.float32
        )
    workbook.close()
    if feature_names is None:
        raise ValueError(f"{path} contains no usable feature columns")
    return feature_names, features, targets


def _read_cnn_scaler(path: Path) -> tuple[dict[str, dict[str, float]], int]:
    workbook = load_workbook(path, data_only=True, read_only=True)
    if "Scaler_Params" not in workbook.sheetnames or "Summary" not in workbook.sheetnames:
        raise ValueError(f"{path} is missing Scaler_Params or Summary")
    scaler_rows = workbook["Scaler_Params"].iter_rows(values_only=True)
    scaler_headers = [str(value) for value in next(scaler_rows)]
    required = (
        "feature_name",
        "train_median",
        "clip_low_p01",
        "clip_high_p99",
        "scaler_mean",
        "scaler_std",
    )
    if any(name not in scaler_headers for name in required):
        raise ValueError(f"{path} has incomplete scaler metadata")
    positions = {name: scaler_headers.index(name) for name in required}
    scaler: dict[str, dict[str, float]] = {}
    for row in scaler_rows:
        name = str(row[positions["feature_name"]])
        scaler[name] = {
            key: float(row[positions[key]])
            for key in required[1:]
        }

    summary_rows = list(workbook["Summary"].iter_rows(values_only=True))
    summary = {str(row[0]): row[1] for row in summary_rows[1:] if row[0] is not None}
    workbook.close()
    try:
        sequence_length = int(summary["Sequence Length (timesteps)"])
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"{path} has no valid CNN sequence length") from exc
    if sequence_length < 1 or not scaler:
        raise ValueError(f"{path} has invalid CNN feature metadata")
    return scaler, sequence_length


def _metrics(actual: np.ndarray, predicted: np.ndarray) -> dict[str, float | int]:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.size == 0 or actual.shape != predicted.shape:
        raise ValueError("Evaluation requires non-empty actual and predicted arrays of equal size")
    errors = np.abs(predicted - actual)
    relative_errors = errors / np.maximum(np.abs(actual), 1e-8)
    return {
        "samples": int(actual.size),
        "mae": float(np.mean(errors)),
        "rmse": float(np.sqrt(np.mean(np.square(errors)))),
        "mape_pct": float(np.mean(relative_errors) * 100.0),
        "within_20pct_pct": float(np.mean(relative_errors <= 0.20) * 100.0),
    }


def _xgb_predict(model: Any, values: np.ndarray, feature_names: list[str], max_log: float) -> np.ndarray:
    import xgboost as xgb

    matrix = xgb.DMatrix(values, feature_names=feature_names)
    best_iteration = getattr(model, "best_iteration", None)
    prediction = (
        model.predict(matrix, iteration_range=(0, best_iteration + 1))
        if best_iteration is not None
        else model.predict(matrix)
    )
    return np.expm1(np.clip(prediction, 0.0, max_log))


def _fit_xgb(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
) -> tuple[Any, int, np.ndarray]:
    import xgboost as xgb

    train_matrix = xgb.DMatrix(
        x_train, label=np.log1p(y_train), feature_names=feature_names
    )
    val_matrix = xgb.DMatrix(
        x_val, label=np.log1p(y_val), feature_names=feature_names
    )
    parameters = {
        "objective": "reg:squarederror",
        "eval_metric": "mae",
        "max_depth": 2,
        "eta": 0.03,
        "min_child_weight": 8,
        "subsample": 0.9,
        "colsample_bytree": 0.9,
        "lambda": 10.0,
        "alpha": 0.1,
        "seed": 42,
        "nthread": 1,
    }
    validation_model = xgb.train(
        parameters,
        train_matrix,
        num_boost_round=300,
        evals=[(val_matrix, "validation")],
        early_stopping_rounds=20,
        verbose_eval=False,
    )
    best_rounds = int(getattr(validation_model, "best_iteration", 0)) + 1
    val_prediction = _xgb_predict(
        validation_model,
        x_val,
        feature_names,
        float(np.log1p(np.max(y_train))),
    )
    return validation_model, best_rounds, val_prediction


def _cnn_predict(model: Any, values: np.ndarray, max_log: float) -> np.ndarray:
    import torch

    model.eval()
    with torch.no_grad():
        tensor = torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32))
        predicted_log = model(tensor).cpu().numpy()
    return np.expm1(np.clip(predicted_log, 0.0, max_log))


def _fit_cnn_validation(
    x_train: np.ndarray,
    y_train_log: np.ndarray,
    x_val: np.ndarray,
    y_val: np.ndarray,
) -> tuple[Any, int, np.ndarray]:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = _build_cnn_bilstm(int(x_train.shape[2]))
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_function = nn.SmoothL1Loss()
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_train_log, dtype=np.float32)),
    )
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(
        dataset,
        batch_size=min(CNN_BATCH_SIZE, len(dataset)),
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    max_log = float(np.log1p(np.max(np.expm1(y_train_log))))
    best_mae = math.inf
    best_state: dict[str, Any] | None = None
    best_epoch = 0
    stale_epochs = 0
    for epoch in range(1, MAX_CNN_EPOCHS + 1):
        model.train()
        for values, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(values), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

        val_prediction = _cnn_predict(model, x_val, max_log)
        score = float(np.mean(np.abs(val_prediction - np.expm1(y_val))))
        if score < best_mae:
            best_mae = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= CNN_PATIENCE:
                break

    if best_state is None:
        raise RuntimeError("CNN-BiLSTM training did not produce a validation checkpoint")
    model.load_state_dict(best_state)
    model.eval()
    return model, best_epoch, _cnn_predict(model, x_val, max_log)


def _fit_cnn_final(
    x_train: np.ndarray,
    y_train_log: np.ndarray,
    feature_count: int,
    epochs: int,
) -> Any:
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, TensorDataset

    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = _build_cnn_bilstm(feature_count)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.01)
    loss_function = nn.SmoothL1Loss()
    dataset = TensorDataset(
        torch.from_numpy(np.ascontiguousarray(x_train, dtype=np.float32)),
        torch.from_numpy(np.asarray(y_train_log, dtype=np.float32)),
    )
    generator = torch.Generator().manual_seed(42)
    loader = DataLoader(
        dataset,
        batch_size=min(CNN_BATCH_SIZE, len(dataset)),
        shuffle=True,
        generator=generator,
        num_workers=0,
    )
    for _ in range(epochs):
        model.train()
        for values, target in loader:
            optimizer.zero_grad(set_to_none=True)
            loss = loss_function(model(values), target)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
    model.eval()
    return model


class CrashLoggerForecaster:
    def __init__(
        self,
        selected_model: str,
        report: dict[str, Any],
        xgb_model: Any,
        cnn_model: Any,
        xgb_features: list[str],
        cnn_features: list[str],
        scaler: dict[str, dict[str, float]],
        sequence_length: int,
        training_median: float,
    ) -> None:
        self.selected_model = selected_model
        self.report = report
        self.xgb_model = xgb_model
        self.cnn_model = cnn_model
        self.xgb_features = xgb_features
        self.cnn_features = cnn_features
        self.scaler = scaler
        self.sequence_length = sequence_length
        self.training_median = training_median

    @property
    def model_id(self) -> str:
        return str(self.report["dataset_fingerprint"])[:16]

    def _cnn_matrix(self, features_by_round: list[dict[str, Any]]) -> np.ndarray:
        sequence = features_by_round[-self.sequence_length :]
        if len(sequence) != self.sequence_length:
            raise ValueError(
                f"Need {self.sequence_length} clean rounds for CNN inference; found {len(sequence)}"
            )
        matrix = np.empty((1, self.sequence_length, len(self.cnn_features)), dtype=np.float32)
        for time_index, row in enumerate(sequence):
            for feature_index, name in enumerate(self.cnn_features):
                settings = self.scaler[name]
                raw_value = row.get(name)
                try:
                    value = float(raw_value)
                except (TypeError, ValueError):
                    value = settings["train_median"]
                if not math.isfinite(value):
                    value = settings["train_median"]
                value = min(settings["clip_high_p99"], max(settings["clip_low_p01"], value))
                standard_deviation = settings["scaler_std"]
                if standard_deviation == 0:
                    raise ValueError(f"Invalid zero scaler standard deviation for {name}")
                matrix[0, time_index, feature_index] = round(
                    (value - settings["scaler_mean"]) / standard_deviation, 6
                )
        return matrix

    def predict_next(self, raw_workbook: Path) -> float:
        rounds, ticks = _load_workbook_rows(raw_workbook)
        feature_names, rows, _ = build_feature_table(rounds, ticks, include_latest=True)
        if not rows:
            raise ValueError(f"{raw_workbook} does not contain enough clean rounds to predict")
        feature_rows = [
            {name: row[name] for name in feature_names}
            for row in rows
        ]
        latest = feature_rows[-1]
        if self.selected_model == "training_median_baseline":
            prediction = self.training_median
        elif self.selected_model == "last_round_baseline":
            prediction = float(latest["current_mult"])
        elif self.selected_model == "xgboost":
            values = np.asarray(
                [
                    [
                        float(latest[name])
                        if latest[name] is not None and math.isfinite(float(latest[name]))
                        else np.nan
                        for name in self.xgb_features
                    ]
                ],
                dtype=np.float32,
            )
            max_log = float(np.log1p(self.report["max_training_target"]))
            prediction = float(_xgb_predict(self.xgb_model, values, self.xgb_features, max_log)[0])
        elif self.selected_model == "cnn_bilstm":
            values = self._cnn_matrix(feature_rows)
            max_log = float(np.log1p(self.report["max_training_target"]))
            prediction = float(_cnn_predict(self.cnn_model, values, max_log)[0])
        else:
            raise RuntimeError(f"Unsupported selected model: {self.selected_model}")
        if not math.isfinite(prediction) or prediction < 1.0:
            raise RuntimeError(f"Selected model returned an invalid multiplier: {prediction}")
        return prediction


def _save_report(path: Path, report: dict[str, Any]) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def _load_cached_model(
    data_dir: Path,
    report: dict[str, Any],
    xgb_features: list[str],
    cnn_features: list[str],
    scaler: dict[str, dict[str, float]],
    sequence_length: int,
) -> CrashLoggerForecaster:
    import torch
    import xgboost as xgb

    artifacts = data_dir / "prediction_lab" / "models"
    xgb_model = None
    cnn_model = None
    selected = report["selected_model"]
    if selected == "xgboost":
        xgb_model = xgb.Booster()
        xgb_model.load_model(str(artifacts / "xgboost.json"))
    elif selected == "cnn_bilstm":
        cnn_model = _build_cnn_bilstm(len(cnn_features))
        state = torch.load(artifacts / "cnn_bilstm.pt", map_location="cpu", weights_only=True)
        cnn_model.load_state_dict(state)
        cnn_model.eval()
    return CrashLoggerForecaster(
        selected,
        report,
        xgb_model,
        cnn_model,
        xgb_features,
        cnn_features,
        scaler,
        sequence_length,
        float(report["training_median"]),
    )


def train_or_load_forecaster(data_dir: Path) -> CrashLoggerForecaster:
    """Train on Train/Val, evaluate once on Test, then return the promoted model."""
    import torch
    import xgboost as xgb

    data_dir = data_dir.resolve()
    xgb_path = data_dir / "xgboost_dataset.xlsx"
    cnn_path = data_dir / "cnn_bilstm_dataset.xlsx"
    raw_path = data_dir / "crash_logger.xlsx"
    for path in (xgb_path, cnn_path, raw_path):
        if not path.is_file():
            raise FileNotFoundError(f"Required Crash_Screen_Logger dataset file not found: {path}")

    xgb_features, xgb_x, xgb_y = _read_xgb_splits(xgb_path)
    cnn_data = load_cnn_bilstm_xlsx(cnn_path)
    cnn_features = list(cnn_data["feature_names"])
    scaler, sequence_length = _read_cnn_scaler(cnn_path)
    if set(cnn_features) != set(scaler):
        raise ValueError("CNN feature list does not match the workbook scaler metadata")
    if not np.allclose(xgb_y["val"], cnn_data["y_reg_val"], rtol=0, atol=1e-4):
        raise ValueError("XGBoost and CNN validation targets do not match")
    if not np.allclose(xgb_y["test"], cnn_data["y_reg_test"], rtol=0, atol=1e-4):
        raise ValueError("XGBoost and CNN test targets do not match")
    for split in ("train", "val", "test"):
        if len(xgb_y[split]) == 0 or len(cnn_data[f"y_reg_{split}"]) == 0:
            raise ValueError(f"Both Excel datasets must have non-empty {split} splits")

    fingerprint = _file_fingerprint([xgb_path, cnn_path])
    model_dir = data_dir / "prediction_lab" / "models"
    model_dir.mkdir(parents=True, exist_ok=True)
    report_path = model_dir / "training_report.json"
    xgb_model_path = model_dir / "xgboost.json"
    cnn_model_path = model_dir / "cnn_bilstm.pt"
    if report_path.is_file():
        cached_report = json.loads(report_path.read_text(encoding="utf-8"))
        if (
            cached_report.get("report_version") == TRAINING_REPORT_VERSION
            and cached_report.get("dataset_fingerprint") == fingerprint
            and (cached_report.get("selected_model") != "xgboost" or xgb_model_path.is_file())
            and (cached_report.get("selected_model") != "cnn_bilstm" or cnn_model_path.is_file())
        ):
            model = _load_cached_model(
                data_dir,
                cached_report,
                xgb_features,
                cnn_features,
                scaler,
                sequence_length,
            )
            model.predict_next(raw_path)
            return model

    torch.manual_seed(42)
    torch.set_num_threads(1)
    xgb_validation_model, best_xgb_rounds, xgb_val_prediction = _fit_xgb(
        xgb_x["train"],
        xgb_y["train"],
        xgb_x["val"],
        xgb_y["val"],
        xgb_features,
    )
    xgb_max_log = float(np.log1p(np.max(xgb_y["train"])))
    xgb_test_prediction = _xgb_predict(
        xgb_validation_model, xgb_x["test"], xgb_features, xgb_max_log
    )
    xgb_train_val = np.concatenate((xgb_x["train"], xgb_x["val"]), axis=0)
    y_train_val = np.concatenate((xgb_y["train"], xgb_y["val"]), axis=0)
    xgb_final = xgb.train(
        {
            "objective": "reg:squarederror",
            "eval_metric": "mae",
            "max_depth": 2,
            "eta": 0.03,
            "min_child_weight": 8,
            "subsample": 0.9,
            "colsample_bytree": 0.9,
            "lambda": 10.0,
            "alpha": 0.1,
            "seed": 42,
            "nthread": 1,
        },
        xgb.DMatrix(
            xgb_train_val,
            label=np.log1p(y_train_val),
            feature_names=xgb_features,
        ),
        num_boost_round=best_xgb_rounds,
        verbose_eval=False,
    )
    xgb_temp = xgb_model_path.with_suffix(".tmp.json")
    xgb_final.save_model(str(xgb_temp))
    os.replace(xgb_temp, xgb_model_path)

    cnn_x_train = cnn_data["X_train"]
    cnn_y_train_log = cnn_data["y_log_train"]
    cnn_x_val = cnn_data["X_val"]
    cnn_val_model, best_cnn_epoch, cnn_val_prediction = _fit_cnn_validation(
        cnn_x_train,
        cnn_y_train_log,
        cnn_x_val,
        cnn_data["y_reg_val"],
    )
    cnn_max_log = float(np.log1p(np.max(cnn_data["y_reg_train"])))
    cnn_test_prediction = _cnn_predict(
        cnn_val_model, cnn_data["X_test"], cnn_max_log
    )
    cnn_x_train_val = np.concatenate((cnn_x_train, cnn_x_val), axis=0)
    cnn_y_train_val_log = np.concatenate(
        (cnn_data["y_log_train"], cnn_data["y_log_val"]), axis=0
    )
    cnn_final = _fit_cnn_final(
        cnn_x_train_val,
        cnn_y_train_val_log,
        len(cnn_features),
        best_cnn_epoch,
    )
    cnn_temp = cnn_model_path.with_suffix(".tmp.pt")
    torch.save(cnn_final.state_dict(), cnn_temp)
    os.replace(cnn_temp, cnn_model_path)

    training_median = float(np.median(xgb_y["train"]))
    validation_baseline = np.full_like(xgb_y["val"], training_median)
    test_baseline = np.full_like(xgb_y["test"], training_median)
    last_val = np.asarray(xgb_x["val"][:, xgb_features.index("current_mult")], dtype=np.float32)
    last_test = np.asarray(xgb_x["test"][:, xgb_features.index("current_mult")], dtype=np.float32)
    candidates = {
        "training_median_baseline": {
            "val": validation_baseline,
            "test": test_baseline,
        },
        "last_round_baseline": {"val": last_val, "test": last_test},
        "xgboost": {"val": xgb_val_prediction, "test": xgb_test_prediction},
        "cnn_bilstm": {"val": cnn_val_prediction, "test": cnn_test_prediction},
    }
    validation_metrics = {
        name: _metrics(xgb_y["val"], values["val"])
        for name, values in candidates.items()
    }
    test_metrics = {
        name: _metrics(xgb_y["test"], values["test"])
        for name, values in candidates.items()
    }
    selected = min(
        validation_metrics,
        key=lambda name: float(validation_metrics[name]["mae"]),
    )
    selection_reason = f"{selected} had the lowest validation MAE"
    if (
        selected != "training_median_baseline"
        and float(test_metrics[selected]["mae"])
        >= float(test_metrics["training_median_baseline"]["mae"])
    ):
        selected = "training_median_baseline"
        selection_reason = (
            "Validation winner failed to beat the training-median baseline on the "
            "held-out test set; retained the baseline."
        )

    report: dict[str, Any] = {
        "report_version": TRAINING_REPORT_VERSION,
        "generated_at": dt.datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset_fingerprint": fingerprint,
        "datasets": {
            "xgboost_workbook": xgb_path.name,
            "cnn_bilstm_workbook": cnn_path.name,
            "xgboost_features": len(xgb_features),
            "cnn_bilstm_features": len(cnn_features),
            "sequence_length": sequence_length,
            "splits": {
                "xgboost": {name: int(len(values)) for name, values in xgb_y.items()},
                "cnn_bilstm": {
                    "train": int(len(cnn_data["y_reg_train"])),
                    "val": int(len(cnn_data["y_reg_val"])),
                    "test": int(len(cnn_data["y_reg_test"])),
                },
            },
        },
        "training_median": training_median,
        "max_training_target": float(np.max(y_train_val)),
        "best_xgboost_rounds": best_xgb_rounds,
        "best_cnn_epoch": best_cnn_epoch,
        "validation_metrics": validation_metrics,
        "test_metrics": test_metrics,
        "selected_model": selected,
        "selection_reason": selection_reason,
        "test_error_ratio_pct": test_metrics[selected]["mape_pct"],
        "test_within_20pct_pct": test_metrics[selected]["within_20pct_pct"],
        "test_sample_count": test_metrics[selected]["samples"],
        "test_set_note": (
            "The chronological Test split is a final baseline promotion gate, not a "
            "probability that a future guess is correct."
        ),
    }
    _save_report(report_path, report)

    selected_xgb = xgb_final if selected == "xgboost" else None
    selected_cnn = cnn_final if selected == "cnn_bilstm" else None
    model = CrashLoggerForecaster(
        selected,
        report,
        selected_xgb,
        selected_cnn,
        xgb_features,
        cnn_features,
        scaler,
        sequence_length,
        training_median,
    )
    model.predict_next(raw_path)
    return model
