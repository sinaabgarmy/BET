#!/usr/bin/env python3
"""
ML Dataset Cleaner & Builder for XGBoost (.xlsx/.csv) and CNN-BiLSTM (.xlsx).

Reads crash_logger.xlsx (Rounds + Live_Ticks), cleans & validates the raw data,
engineers leak-free causal features, removes constant/dead features, clips
heavy-tail feature outliers using train-only quantiles, applies train-only
StandardScaler normalization, computes class weights, and writes ready-to-train
Excel workbooks into data/:

  1. data/xgboost_dataset.xlsx
     - Train, Val, Test (chronological 70/15/15 splits, zero leakage)
     - Data_Quality_Report (feature stats, missingness, class balance, weights)
  2. data/cnn_bilstm_dataset.xlsx
     - Train_Sequences, Val_Sequences, Test_Sequences (sample_id, timestep, scaled features)
     - Targets (per-sample regression, log-regression, binary >=2x, 4-class color targets)
     - Scaler_Params (train-fitted medians, clip bounds, mean, std for live inference)
     - Summary (3D tensor shapes, dropped zero-variance features, class weights)
  3. data/dataset_metadata.json (machine-readable schema & class weights)

Also provides load_xgboost_xlsx() and load_cnn_bilstm_xlsx() helpers to load
the .xlsx files directly into 2D/3D NumPy arrays ready for XGBoost / PyTorch / Keras.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import json
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter


ROLLING_WINDOWS = (3, 5, 7, 14, 26)
NUM_LAGS = 10


def _safe_float(val: Any, default: float = np.nan) -> float:
    if val is None or val == "":
        return default
    try:
        if isinstance(val, str):
            val = val.strip().rstrip("xX").replace(",", "").replace(" ", "")
        f = float(val)
        return f if math.isfinite(f) else default
    except (ValueError, TypeError):
        return default


def _safe_int(val: Any, default: int = -1) -> int:
    f = _safe_float(val, default=np.nan)
    return int(round(f)) if not math.isnan(f) else default


def _parse_ts(val: Any) -> Optional[dt.datetime]:
    if isinstance(val, dt.datetime):
        return val
    if not val:
        return None
    s = str(val).strip()
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S"):
        try:
            return dt.datetime.strptime(s, fmt)
        except ValueError:
            continue
    return None


def _color_tier(mult: float) -> int:
    """0=amber (<2x), 1=red (2-5x), 2=blue (5-10x), 3=green (>=10x)."""
    if mult < 2.0:
        return 0
    if mult < 5.0:
        return 1
    if mult < 10.0:
        return 2
    return 3


def _style_header_row(ws, headers: Sequence[str]) -> None:
    fill = PatternFill(start_color="1F2937", end_color="1F2937", fill_type="solid")
    font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
    ws.append(list(headers))
    for col_idx, name in enumerate(headers, start=1):
        cell = ws.cell(row=1, column=col_idx)
        cell.fill = fill
        cell.font = font
        cell.alignment = Alignment(horizontal="center", vertical="center")
        ws.column_dimensions[get_column_letter(col_idx)].width = max(13, min(28, len(str(name)) + 3))
    ws.freeze_panes = "A2"


def _atomic_save_workbook(wb: Workbook, path: Path) -> Path:
    """Crash-safe atomic save with Windows file-lock fallback."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_name(path.stem + ".tmp" + path.suffix)
    wb.save(tmp_path)
    try:
        os.replace(tmp_path, path)
        return path
    except PermissionError:
        # Target .xlsx is currently open in Microsoft Excel on Windows
        fallback = path.with_name(path.stem + "_latest" + path.suffix)
        os.replace(tmp_path, fallback)
        return fallback


def _load_workbook_rows(excel_path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    wb = load_workbook(excel_path, data_only=True, read_only=True)

    def _sheet_to_dicts(name: str) -> List[Dict[str, Any]]:
        if name not in wb.sheetnames:
            return []
        ws = wb[name]
        rows = list(ws.iter_rows(values_only=True))
        if len(rows) < 2:
            return []
        headers = [str(h).strip() if h is not None else f"col_{i}" for i, h in enumerate(rows[0])]
        out: List[Dict[str, Any]] = []
        for r in rows[1:]:
            if all(v is None or v == "" for v in r):
                continue
            out.append({headers[i]: (r[i] if i < len(r) else None) for i in range(len(headers))})
        return out

    rounds = _sheet_to_dicts("Rounds")
    ticks = _sheet_to_dicts("Live_Ticks")
    wb.close()
    return rounds, ticks


def _clean_and_deduplicate_rounds(rounds: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], int]:
    """
    Sort chronologically, drop invalid multipliers (< 1.00 or NaN), and remove
    exact duplicate timestamp+result rows so training data stays clean.
    """
    seen: set = set()
    cleaned: List[Dict[str, Any]] = []
    dropped = 0
    for r in rounds:
        val = _safe_float(r.get("Result Value", r.get("Result")))
        if math.isnan(val) or val < 1.0 or val > 100000.0:
            dropped += 1
            continue
        ts_str = str(r.get("Timestamp", "")).strip()
        key = (ts_str, round(val, 2))
        if ts_str and key in seen:
            dropped += 1
            continue
        seen.add(key)
        cleaned.append(r)

    # Sort chronologically if timestamps exist
    if cleaned and _parse_ts(cleaned[0].get("Timestamp")) is not None:
        cleaned.sort(key=lambda x: _parse_ts(x.get("Timestamp")) or dt.datetime.min)
    return cleaned, dropped


def _aggregate_ticks_by_round(ticks: List[Dict[str, Any]]) -> Dict[int, Dict[str, float]]:
    grouped: Dict[int, List[Dict[str, Any]]] = {}
    for row in ticks:
        rnum = _safe_int(row.get("Round #"), default=-1)
        if rnum <= 0:
            continue
        grouped.setdefault(rnum, []).append(row)

    stats: Dict[int, Dict[str, float]] = {}
    prev_end_ts: Optional[dt.datetime] = None

    for rnum in sorted(grouped.keys()):
        r_ticks = grouped[rnum]
        times = [_parse_ts(t.get("Timestamp")) for t in r_ticks]
        valid_times = [t for t in times if t is not None]
        mults = [_safe_float(t.get("Numeric Value", t.get("Live Multiplier"))) for t in r_ticks]
        bettors = [_safe_float(t.get("Bettors")) for t in r_ticks]
        cashouts = [_safe_float(t.get("Bet Amount", t.get("Cashouts"))) for t in r_ticks]

        valid_bettors = [b for b in bettors if not math.isnan(b)]
        valid_cashouts = [a for a in cashouts if not math.isnan(a)]

        duration = 0.0
        if len(valid_times) >= 2:
            duration = max(0.0, (valid_times[-1] - valid_times[0]).total_seconds())

        inter_gap = 0.0
        if prev_end_ts is not None and valid_times:
            inter_gap = max(0.0, (valid_times[0] - prev_end_ts).total_seconds())
        if valid_times:
            prev_end_ts = valid_times[-1]

        rates: List[float] = []
        time_to_2x = -1.0
        t0 = valid_times[0] if valid_times else None
        for i in range(len(r_ticks)):
            if time_to_2x < 0 and not math.isnan(mults[i]) and mults[i] >= 2.0 and t0 and times[i]:
                time_to_2x = max(0.0, (times[i] - t0).total_seconds())  # type: ignore[operator]
            if i > 0 and times[i] and times[i - 1] and not math.isnan(mults[i]) and not math.isnan(mults[i - 1]):
                dt_s = (times[i] - times[i - 1]).total_seconds()  # type: ignore[operator]
                if dt_s > 0.01:
                    rates.append((mults[i] - mults[i - 1]) / dt_s)

        b_start = valid_bettors[0] if valid_bettors else np.nan
        b_end = valid_bettors[-1] if valid_bettors else np.nan
        b_delta = (b_start - b_end) if (not math.isnan(b_start) and not math.isnan(b_end)) else np.nan
        b_ratio = (b_delta / max(1.0, b_start)) if not math.isnan(b_delta) else np.nan

        c_start = valid_cashouts[0] if valid_cashouts else np.nan
        c_end = valid_cashouts[-1] if valid_cashouts else np.nan
        c_max = float(np.max(valid_cashouts)) if valid_cashouts else np.nan
        c_delta = (c_end - c_start) if (not math.isnan(c_start) and not math.isnan(c_end)) else np.nan

        stats[rnum] = {
            "round_duration_sec": duration,
            "tick_count": float(len(r_ticks)),
            "growth_rate_mean": float(np.mean(rates)) if rates else 0.0,
            "growth_rate_max": float(np.max(rates)) if rates else 0.0,
            "time_to_2x_sec": time_to_2x,
            "inter_round_gap_sec": inter_gap,
            "bettors_start": b_start,
            "bettors_end": b_end,
            "bettors_delta": b_delta,
            "bettors_drop_ratio": b_ratio,
            "cashouts_start": c_start,
            "cashouts_end": c_end,
            "cashouts_max": c_max,
            "cashouts_delta": c_delta,
        }

    return stats


def _rolling_skew(arr: np.ndarray) -> float:
    if len(arr) < 3:
        return 0.0
    std = float(np.std(arr))
    if std < 1e-9:
        return 0.0
    mean = float(np.mean(arr))
    return float(np.mean(((arr - mean) / std) ** 3))


def build_feature_table(
    rounds: List[Dict[str, Any]],
    ticks: List[Dict[str, Any]],
    include_latest: bool = False,
) -> Tuple[List[str], List[Dict[str, Any]], int]:
    cleaned_rounds, dropped_rounds = _clean_and_deduplicate_rounds(rounds)
    tick_stats = _aggregate_ticks_by_round(ticks)

    mults: List[float] = []
    log_mults: List[float] = []
    tiers: List[int] = []
    bettors_hist: List[float] = []
    cashout_hist: List[float] = []

    for r in cleaned_rounds:
        val = _safe_float(r.get("Result Value", r.get("Result")))
        mults.append(val)
        log_mults.append(math.log1p(val))
        tiers.append(_color_tier(val))

        rnum = _safe_int(r.get("Round #"), default=-1)
        ts_info = tick_stats.get(rnum, {})
        b_val = _safe_float(r.get("Bettors"))
        if math.isnan(b_val):
            b_val = ts_info.get("bettors_start", np.nan)
        c_val = _safe_float(r.get("Bet Amount", r.get("Cashouts")))
        if math.isnan(c_val):
            c_val = ts_info.get("cashouts_end", np.nan)
        bettors_hist.append(b_val)
        cashout_hist.append(c_val)

    n = len(cleaned_rounds)
    if n < 2:
        return [], [], dropped_rounds

    ewma_m = mults[0]
    ewma_lm = log_mults[0]
    alpha = 0.30

    streak_below_2 = 0
    streak_above_2 = 0
    rounds_since_5 = 0
    rounds_since_10 = 0
    rounds_since_50 = 0

    rows_out: List[Dict[str, Any]] = []

    row_count = n if include_latest else n - 1
    for i in range(row_count):
        r = cleaned_rounds[i]
        m = mults[i]
        lm = log_mults[i]
        rnum = _safe_int(r.get("Round #"), default=i + 1)
        ts_info = tick_stats.get(rnum, {})

        if m < 2.0:
            streak_below_2 += 1
            streak_above_2 = 0
        else:
            streak_above_2 += 1
            streak_below_2 = 0

        rounds_since_5 = 0 if m >= 5.0 else rounds_since_5 + 1
        rounds_since_10 = 0 if m >= 10.0 else rounds_since_10 + 1
        rounds_since_50 = 0 if m >= 50.0 else rounds_since_50 + 1

        ewma_m = alpha * m + (1.0 - alpha) * ewma_m
        ewma_lm = alpha * lm + (1.0 - alpha) * ewma_lm

        feat: Dict[str, Any] = {
            "round_index": i + 1,
            "round_number": rnum,
            "current_mult": round(m, 4),
            "current_log_mult": round(lm, 6),
            "current_color_tier": tiers[i],
            "ewma_mult_03": round(ewma_m, 4),
            "ewma_log_mult_03": round(ewma_lm, 6),
            "streak_below_2x": streak_below_2,
            "streak_above_2x": streak_above_2,
            "rounds_since_5x": rounds_since_5,
            "rounds_since_10x": rounds_since_10,
            "rounds_since_50x": rounds_since_50,
        }

        for lag in range(1, NUM_LAGS + 1):
            idx = i - lag
            feat[f"mult_lag_{lag}"] = round(mults[idx], 4) if idx >= 0 else np.nan
            feat[f"log_mult_lag_{lag}"] = round(log_mults[idx], 6) if idx >= 0 else np.nan
            if lag <= 7:
                feat[f"color_lag_{lag}"] = tiers[idx] if idx >= 0 else -1

        feat["diff_lag0_lag1"] = round(m - mults[i - 1], 4) if i >= 1 else 0.0
        feat["log_diff_lag0_lag1"] = round(lm - log_mults[i - 1], 6) if i >= 1 else 0.0

        for w in ROLLING_WINDOWS:
            start = max(0, i - w + 1)
            win = np.array(mults[start : i + 1], dtype=np.float64)
            lwin = np.array(log_mults[start : i + 1], dtype=np.float64)
            w_mean = float(np.mean(win))
            w_std = float(np.std(win))
            feat[f"roll_mean_{w}"] = round(w_mean, 4)
            feat[f"roll_std_{w}"] = round(w_std, 4)
            feat[f"roll_median_{w}"] = round(float(np.median(win)), 4)
            feat[f"roll_min_{w}"] = round(float(np.min(win)), 4)
            feat[f"roll_max_{w}"] = round(float(np.max(win)), 4)
            feat[f"roll_skew_{w}"] = round(_rolling_skew(win), 4)
            feat[f"roll_log_mean_{w}"] = round(float(np.mean(lwin)), 6)
            feat[f"roll_log_std_{w}"] = round(float(np.std(lwin)), 6)
            feat[f"pct_below_2x_{w}"] = round(float(np.mean(win < 2.0)), 4)
            feat[f"pct_2x_to_5x_{w}"] = round(float(np.mean((win >= 2.0) & (win < 5.0))), 4)
            feat[f"pct_5x_to_10x_{w}"] = round(float(np.mean((win >= 5.0) & (win < 10.0))), 4)
            feat[f"pct_above_10x_{w}"] = round(float(np.mean(win >= 10.0)), 4)

        w7_mean = feat["roll_mean_7"]
        w7_std = feat["roll_std_7"]
        feat["zscore_vs_7"] = round((m - w7_mean) / max(w7_std, 1e-6), 4)
        feat["ratio_to_roll7_mean"] = round(m / max(w7_mean, 1e-6), 4)

        # Bettors & Cashouts dynamics
        b_cur = bettors_hist[i]
        c_cur = cashout_hist[i]
        b_win = [x for x in bettors_hist[max(0, i - 4) : i + 1] if not math.isnan(x)]
        c_win = [x for x in cashout_hist[max(0, i - 4) : i + 1] if not math.isnan(x)]

        b_mean5 = float(np.mean(b_win)) if b_win else np.nan
        b_std5 = float(np.std(b_win)) if b_win else np.nan
        c_mean5 = float(np.mean(c_win)) if c_win else np.nan
        c_std5 = float(np.std(c_win)) if c_win else np.nan

        feat["bettors_count"] = b_cur
        feat["bettors_start"] = ts_info.get("bettors_start", b_cur)
        feat["bettors_end"] = ts_info.get("bettors_end", b_cur)
        feat["bettors_delta"] = ts_info.get("bettors_delta", 0.0)
        feat["bettors_drop_ratio"] = ts_info.get("bettors_drop_ratio", 0.0)
        feat["bettors_roll_mean_5"] = round(b_mean5, 3) if not math.isnan(b_mean5) else np.nan
        feat["bettors_zscore_5"] = (
            round((b_cur - b_mean5) / max(b_std5, 1e-6), 4)
            if (not math.isnan(b_cur) and not math.isnan(b_mean5) and not math.isnan(b_std5))
            else 0.0
        )

        feat["cashouts_count"] = c_cur
        feat["cashouts_start"] = ts_info.get("cashouts_start", c_cur)
        feat["cashouts_end"] = ts_info.get("cashouts_end", c_cur)
        feat["cashouts_max"] = ts_info.get("cashouts_max", c_cur)
        feat["cashouts_delta"] = ts_info.get("cashouts_delta", 0.0)
        feat["cashouts_roll_mean_5"] = round(c_mean5, 3) if not math.isnan(c_mean5) else np.nan
        feat["cashouts_zscore_5"] = (
            round((c_cur - c_mean5) / max(c_std5, 1e-6), 4)
            if (not math.isnan(c_cur) and not math.isnan(c_mean5) and not math.isnan(c_std5))
            else 0.0
        )
        feat["cashout_to_bettors_ratio"] = (
            round(c_cur / max(1.0, b_cur), 4)
            if (not math.isnan(c_cur) and not math.isnan(b_cur))
            else np.nan
        )

        # Live trajectory features
        feat["round_duration_sec"] = round(ts_info.get("round_duration_sec", 0.0), 4)
        feat["tick_count"] = ts_info.get("tick_count", 0.0)
        feat["growth_rate_mean"] = round(ts_info.get("growth_rate_mean", 0.0), 4)
        feat["growth_rate_max"] = round(ts_info.get("growth_rate_max", 0.0), 4)
        feat["time_to_2x_sec"] = round(ts_info.get("time_to_2x_sec", -1.0), 4)
        feat["inter_round_gap_sec"] = round(ts_info.get("inter_round_gap_sec", 0.0), 4)

        ts = _parse_ts(r.get("Timestamp"))
        if ts is not None:
            feat["hour_sin"] = round(math.sin(2.0 * math.pi * ts.hour / 24.0), 6)
            feat["hour_cos"] = round(math.cos(2.0 * math.pi * ts.hour / 24.0), 6)
            feat["minute_sin"] = round(math.sin(2.0 * math.pi * ts.minute / 60.0), 6)
            feat["minute_cos"] = round(math.cos(2.0 * math.pi * ts.minute / 60.0), 6)
            feat["day_of_week"] = ts.weekday()
        else:
            feat["hour_sin"] = 0.0
            feat["hour_cos"] = 1.0
            feat["minute_sin"] = 0.0
            feat["minute_cos"] = 1.0
            feat["day_of_week"] = 0

        feat["ocr_conf"] = _safe_float(r.get("OCR Conf"), default=0.0)
        feat["crossval_match"] = 1 if str(r.get("Cross-Val", "")).strip() == "MATCH" else 0
        feat["color_check_ok"] = 1 if str(r.get("Color Check", "")).strip() in ("OK", "BOUNDARY_OK") else 0

        if i + 1 < n:
            next_m = mults[i + 1]
            feat["target_next_mult"] = round(next_m, 4)
            feat["target_next_log_mult"] = round(math.log1p(next_m), 6)
            feat["target_next_above_2x"] = 1 if next_m >= 2.0 else 0
            feat["target_next_color_class"] = _color_tier(next_m)

        rows_out.append(feat)

    # Chronological 70 / 15 / 15 split (strictly no random shuffle leakage)
    total = len(rows_out)
    n_train = max(1, int(total * 0.70))
    n_val = max(0, int(total * 0.15))
    for idx, row in enumerate(rows_out):
        if idx < n_train:
            row["split"] = "train"
        elif idx < n_train + n_val:
            row["split"] = "val"
        else:
            row["split"] = "test"

    feature_cols = [
        k for k in rows_out[0].keys()
        if not k.startswith("target_") and k not in ("round_index", "round_number", "split")
    ]
    return feature_cols, rows_out, dropped_rounds


def load_latest_feature_row(excel_path: Path | str) -> Dict[str, Any]:
    """Build the unlabeled feature row for the latest observed logger round."""
    rounds, ticks = _load_workbook_rows(Path(excel_path))
    feature_names, rows, _ = build_feature_table(rounds, ticks, include_latest=True)
    if not rows:
        raise ValueError(f"{excel_path} does not contain enough clean rounds for inference")
    latest = rows[-1]
    return {name: latest[name] for name in feature_names}


def _compute_class_weights(labels: Sequence[int], num_classes: int) -> Dict[int, float]:
    counts = collections.Counter(labels)
    total = max(1, len(labels))
    weights: Dict[int, float] = {}
    for cls in range(num_classes):
        c = counts.get(cls, 0)
        weights[cls] = round(total / (num_classes * max(1, c)), 4)
    return weights


def export_ml_datasets(
    excel_path: Path,
    out_dir: Path,
    seq_len: int = 14,
) -> Dict[str, Any]:
    """
    Clean logged data and build ready-to-train Excel datasets for BOTH XGBoost
    (xgboost_dataset.xlsx + .csv) and CNN-BiLSTM (cnn_bilstm_dataset.xlsx).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if not excel_path.exists():
        return {"status": "skipped", "reason": f"{excel_path} not found"}

    rounds, ticks = _load_workbook_rows(excel_path)
    all_feature_cols, rows, dropped_rounds = build_feature_table(rounds, ticks)
    if not rows:
        return {"status": "skipped", "reason": "Need at least 2 clean rounds to build ML datasets"}

    n_rows = len(rows)
    n_all_feat = len(all_feature_cols)

    # Convert features to matrix for cleaning, variance filtering, clipping & scaling
    raw_mat = np.zeros((n_rows, n_all_feat), dtype=np.float64)
    for r_idx, row in enumerate(rows):
        for c_idx, col in enumerate(all_feature_cols):
            val = row[col]
            raw_mat[r_idx, c_idx] = np.nan if val is None else float(val)

    train_mask = np.array([r["split"] == "train" for r in rows], dtype=bool)
    train_raw = raw_mat[train_mask] if np.any(train_mask) else raw_mat

    # 1. Fit medians strictly on train split
    col_medians = np.nanmedian(train_raw, axis=0)
    col_medians = np.where(np.isnan(col_medians), 0.0, col_medians)

    filled_mat = raw_mat.copy()
    nan_inds = np.where(np.isnan(filled_mat))
    filled_mat[nan_inds] = np.take(col_medians, nan_inds[1])

    # 2. Identify & drop zero-variance (constant) features on train split for CNN-BiLSTM
    train_filled = filled_mat[train_mask] if np.any(train_mask) else filled_mat
    train_stds_raw = np.std(train_filled, axis=0)
    active_indices = [idx for idx, s in enumerate(train_stds_raw) if s > 1e-8]
    dropped_const_cols = [all_feature_cols[idx] for idx, s in enumerate(train_stds_raw) if s <= 1e-8]
    if not active_indices:
        active_indices = list(range(n_all_feat))
        dropped_const_cols = []

    active_feature_cols = [all_feature_cols[i] for i in active_indices]
    act_mat = filled_mat[:, active_indices]
    act_train = act_mat[train_mask] if np.any(train_mask) else act_mat

    # 3. Train-only outlier clipping [1st, 99th percentile] + StandardScaler
    clip_low = np.percentile(act_train, 1.0, axis=0)
    clip_high = np.percentile(act_train, 99.0, axis=0)
    clipped_mat = np.clip(act_mat, clip_low, clip_high)
    clipped_train = clipped_mat[train_mask] if np.any(train_mask) else clipped_mat

    scaler_mean = np.mean(clipped_train, axis=0)
    scaler_std = np.std(clipped_train, axis=0)
    scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std)
    scaled_mat = np.round((clipped_mat - scaler_mean) / scaler_std, 6)

    # Class balance & weights (on train split)
    train_bin = [int(r["target_next_above_2x"]) for r in rows if r["split"] == "train"]
    train_cls = [int(r["target_next_color_class"]) for r in rows if r["split"] == "train"]
    pos_cnt = sum(train_bin)
    neg_cnt = len(train_bin) - pos_cnt
    scale_pos_weight = round(neg_cnt / max(1, pos_cnt), 4)
    cls_weights = _compute_class_weights(train_cls, num_classes=4)

    # -----------------------------------------------------------------------
    # Export 1: XGBoost Ready-to-Train Workbook (.xlsx) + CSV
    # -----------------------------------------------------------------------
    xgb_headers = list(rows[0].keys())
    xgb_csv = out_dir / "xgboost_dataset.csv"
    tmp_csv = xgb_csv.with_suffix(".csv.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=xgb_headers)
        writer.writeheader()
        for row in rows:
            writer.writerow({k: ("" if (isinstance(v, float) and math.isnan(v)) else v) for k, v in row.items()})
    os.replace(tmp_csv, xgb_csv)

    wb_xgb = Workbook()
    ws_tr = wb_xgb.active
    ws_tr.title = "Train"
    ws_va = wb_xgb.create_sheet("Val")
    ws_te = wb_xgb.create_sheet("Test")
    ws_dq = wb_xgb.create_sheet("Data_Quality_Report")

    for ws in (ws_tr, ws_va, ws_te):
        _style_header_row(ws, xgb_headers)

    for row in rows:
        vals = [None if (isinstance(row[h], float) and math.isnan(row[h])) else row[h] for h in xgb_headers]
        if row["split"] == "train":
            ws_tr.append(vals)
        elif row["split"] == "val":
            ws_va.append(vals)
        else:
            ws_te.append(vals)

    _style_header_row(ws_dq, ["Metric / Feature", "Value / Missing %", "Train Mean", "Train Std", "Status"])
    ws_dq.append(["Total Clean Supervised Rows", n_rows, "", "", "READY"])
    ws_dq.append(["Dropped Invalid/Duplicate Rounds", dropped_rounds, "", "", "CLEANED"])
    ws_dq.append(["XGBoost scale_pos_weight (>=2x)", scale_pos_weight, "", "", f"pos={pos_cnt}, neg={neg_cnt}"])
    ws_dq.append(["4-Class Weights (0..3)", json.dumps(cls_weights), "", "", "BALANCED"])
    for idx, col in enumerate(all_feature_cols):
        miss_pct = round(100.0 * float(np.mean(np.isnan(raw_mat[:, idx]))), 2)
        m_val = round(float(np.mean(train_filled[:, idx])), 4)
        s_val = round(float(train_stds_raw[idx]), 4)
        status = "CONSTANT_DROPPED_IN_LSTM" if col in dropped_const_cols else "ACTIVE"
        ws_dq.append([col, f"{miss_pct}%", m_val, s_val, status])

    xgb_xlsx = _atomic_save_workbook(wb_xgb, out_dir / "xgboost_dataset.xlsx")

    # -----------------------------------------------------------------------
    # Export 2: CNN-BiLSTM Ready-to-Train Workbook (.xlsx) — NO .npz needed!
    # -----------------------------------------------------------------------
    eff_seq_len = min(seq_len, n_rows)
    wb_lstm = Workbook()
    ws_seq_tr = wb_lstm.active
    ws_seq_tr.title = "Train_Sequences"
    ws_seq_va = wb_lstm.create_sheet("Val_Sequences")
    ws_seq_te = wb_lstm.create_sheet("Test_Sequences")
    ws_targets = wb_lstm.create_sheet("Targets")
    ws_scaler = wb_lstm.create_sheet("Scaler_Params")
    ws_summary = wb_lstm.create_sheet("Summary")

    seq_headers = ["sample_id", "timestep", "round_number"] + active_feature_cols
    for ws in (ws_seq_tr, ws_seq_va, ws_seq_te):
        _style_header_row(ws, seq_headers)

    _style_header_row(
        ws_targets,
        [
            "sample_id",
            "split",
            "end_round_number",
            "target_next_mult",
            "target_next_log_mult",
            "target_next_above_2x",
            "target_next_color_class",
        ],
    )

    split_seq_counts = {"train": 0, "val": 0, "test": 0}
    sample_id = 0
    for end_idx in range(eff_seq_len - 1, n_rows):
        start_idx = end_idx - eff_seq_len + 1
        split_name = str(rows[end_idx]["split"])
        split_seq_counts[split_name] += 1
        target_ws = ws_seq_tr if split_name == "train" else (ws_seq_va if split_name == "val" else ws_seq_te)

        for t_step, r_i in enumerate(range(start_idx, end_idx + 1)):
            target_ws.append(
                [sample_id, t_step, rows[r_i]["round_number"]] + [float(x) for x in scaled_mat[r_i]]
            )

        ws_targets.append([
            sample_id,
            split_name,
            rows[end_idx]["round_number"],
            rows[end_idx]["target_next_mult"],
            rows[end_idx]["target_next_log_mult"],
            rows[end_idx]["target_next_above_2x"],
            rows[end_idx]["target_next_color_class"],
        ])
        sample_id += 1

    _style_header_row(
        ws_scaler,
        ["feature_name", "train_median", "clip_low_p01", "clip_high_p99", "scaler_mean", "scaler_std"],
    )
    for loc_i, orig_i in enumerate(active_indices):
        ws_scaler.append([
            active_feature_cols[loc_i],
            round(float(col_medians[orig_i]), 6),
            round(float(clip_low[loc_i]), 6),
            round(float(clip_high[loc_i]), 6),
            round(float(scaler_mean[loc_i]), 6),
            round(float(scaler_std[loc_i]), 6),
        ])

    n_active = len(active_feature_cols)
    _style_header_row(ws_summary, ["Property", "Value"])
    ws_summary.append(["Generated At", dt.datetime.now().isoformat(timespec="seconds")])
    ws_summary.append(["Source Excel", str(excel_path)])
    ws_summary.append(["Sequence Length (timesteps)", eff_seq_len])
    ws_summary.append(["Active Standardized Features", n_active])
    ws_summary.append(["Dropped Constant Features", ", ".join(dropped_const_cols) if dropped_const_cols else "None"])
    ws_summary.append(["Train Tensor Shape (N, T, F)", f"({split_seq_counts['train']}, {eff_seq_len}, {n_active})"])
    ws_summary.append(["Val Tensor Shape (N, T, F)", f"({split_seq_counts['val']}, {eff_seq_len}, {n_active})"])
    ws_summary.append(["Test Tensor Shape (N, T, F)", f"({split_seq_counts['test']}, {eff_seq_len}, {n_active})"])
    ws_summary.append(["Binary scale_pos_weight", scale_pos_weight])
    ws_summary.append(["4-Class Balanced Weights", json.dumps(cls_weights)])
    ws_summary.append(["How to Load in Python", "from dataset_builder import load_cnn_bilstm_xlsx; data = load_cnn_bilstm_xlsx('data/cnn_bilstm_dataset.xlsx')"])

    lstm_xlsx = _atomic_save_workbook(wb_lstm, out_dir / "cnn_bilstm_dataset.xlsx")

    # -----------------------------------------------------------------------
    # Export 3: Metadata JSON
    # -----------------------------------------------------------------------
    meta = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "source_excel": str(excel_path),
        "cleaned_tabular_rows": n_rows,
        "dropped_invalid_or_duplicate_rounds": dropped_rounds,
        "xgboost_xlsx": str(xgb_xlsx.name),
        "xgboost_csv": str(xgb_csv.name),
        "xgboost_num_features": n_all_feat,
        "xgboost_scale_pos_weight": scale_pos_weight,
        "cnn_bilstm_xlsx": str(lstm_xlsx.name),
        "cnn_bilstm_seq_len": eff_seq_len,
        "cnn_bilstm_active_features": n_active,
        "cnn_bilstm_dropped_constant_features": dropped_const_cols,
        "cnn_bilstm_shapes": {
            "train": [split_seq_counts["train"], eff_seq_len, n_active],
            "val": [split_seq_counts["val"], eff_seq_len, n_active],
            "test": [split_seq_counts["test"], eff_seq_len, n_active],
        },
        "class_weights_4tier": cls_weights,
    }
    meta_path = out_dir / "dataset_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "status": "ok",
        "xgboost_xlsx": str(xgb_xlsx),
        "xgboost_csv": str(xgb_csv),
        "cnn_bilstm_xlsx": str(lstm_xlsx),
        "metadata_json": str(meta_path),
        "tabular_rows": n_rows,
        "active_features": n_active,
        "sequence_shapes": meta["cnn_bilstm_shapes"],
    }


def load_cnn_bilstm_xlsx(xlsx_path: Path | str) -> Dict[str, Any]:
    """
    Ready-to-train loader: reads cnn_bilstm_dataset.xlsx directly into 3D float32
    NumPy tensors (N, seq_len, num_features) and targets for PyTorch or TensorFlow.
    """
    wb = load_workbook(Path(xlsx_path), data_only=True, read_only=True)

    # Read Targets sheet
    tgt_rows = list(wb["Targets"].iter_rows(values_only=True))
    targets_by_id: Dict[int, Dict[str, Any]] = {}
    for r in tgt_rows[1:]:
        if r[0] is None:
            continue
        sid = int(r[0])
        targets_by_id[sid] = {
            "split": str(r[1]),
            "y_reg": float(r[3]),
            "y_log": float(r[4]),
            "y_bin": int(r[5]),
            "y_cls": int(r[6]),
        }

    def _read_split(sheet_name: str) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, List[str]]:
        rows = list(wb[sheet_name].iter_rows(values_only=True))
        headers = [str(h) for h in rows[0]]
        feat_names = headers[3:]
        grouped: Dict[int, List[Tuple[int, List[float]]]] = {}
        for r in rows[1:]:
            if r[0] is None:
                continue
            sid = int(r[0])
            tstep = int(r[1])
            vals = [float(x) if x is not None else 0.0 for x in r[3:]]
            grouped.setdefault(sid, []).append((tstep, vals))

        if not grouped:
            return (
                np.empty((0, 0, len(feat_names)), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.float32),
                np.empty((0,), dtype=np.int64),
                np.empty((0,), dtype=np.int64),
                feat_names,
            )

        sids = sorted(grouped.keys())
        seqs = []
        y_reg, y_log, y_bin, y_cls = [], [], [], []
        for sid in sids:
            ordered = sorted(grouped[sid], key=lambda x: x[0])
            seqs.append([v for _, v in ordered])
            t = targets_by_id[sid]
            y_reg.append(t["y_reg"])
            y_log.append(t["y_log"])
            y_bin.append(t["y_bin"])
            y_cls.append(t["y_cls"])

        return (
            np.array(seqs, dtype=np.float32),
            np.array(y_reg, dtype=np.float32),
            np.array(y_log, dtype=np.float32),
            np.array(y_bin, dtype=np.int64),
            np.array(y_cls, dtype=np.int64),
            feat_names,
        )

    X_tr, y_reg_tr, y_log_tr, y_bin_tr, y_cls_tr, feat_names = _read_split("Train_Sequences")
    X_va, y_reg_va, y_log_va, y_bin_va, y_cls_va, _ = _read_split("Val_Sequences")
    X_te, y_reg_te, y_log_te, y_bin_te, y_cls_te, _ = _read_split("Test_Sequences")
    wb.close()

    return {
        "feature_names": feat_names,
        "X_train": X_tr, "y_reg_train": y_reg_tr, "y_log_train": y_log_tr, "y_bin_train": y_bin_tr, "y_cls_train": y_cls_tr,
        "X_val": X_va, "y_reg_val": y_reg_va, "y_log_val": y_log_va, "y_bin_val": y_bin_va, "y_cls_val": y_cls_va,
        "X_test": X_te, "y_reg_test": y_reg_te, "y_log_test": y_log_te, "y_bin_test": y_bin_te, "y_cls_test": y_cls_te,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Clean logged crash data and build ready-to-train XGBoost (.xlsx) and CNN-BiLSTM (.xlsx) datasets."
    )
    default_dir = Path(".") if Path.cwd().name.lower() == "data" else Path("data")
    parser.add_argument("--input", type=Path, default=default_dir / "crash_logger.xlsx", help="Path to crash_logger.xlsx")
    parser.add_argument("--out-dir", type=Path, default=default_dir, help="Output directory (default: data/)")
    parser.add_argument("--seq-len", type=int, default=14, help="CNN-BiLSTM sequence window length (default: 14)")
    args = parser.parse_args(argv)
    summary = export_ml_datasets(args.input, args.out_dir, seq_len=args.seq_len)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())