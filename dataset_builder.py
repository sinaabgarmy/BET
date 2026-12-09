#!/usr/bin/env python3
"""
ML Dataset Builder for XGBoost (tabular) and CNN-BiLSTM (3D sequence tensors).

Reads the logged Excel workbook (crash_logger.xlsx) containing Rounds and
Live_Ticks sheets, engineers leak-free domain features from:
  1. Live Multiplier trajectory (duration, velocity, time-to-2x, inter-round gap)
  2. Bettors / Cashouts count dynamics (start, end, delta, cashout ratio, rolling z-scores)
  3. Bet Amount dynamics (start, end, delta, average bet per bettor)
  4. Results History dynamics (lags 1..10, multi-window rolling stats for w=3,5,7,14,26,
     tier ratios, streaks, spike gaps, EWMA, cyclical time, OCR quality flags)

Outputs into the target data directory (default: data/):
  - xgboost_dataset.csv        (2D tabular dataset with features + targets + split column)
  - cnn_bilstm_dataset.npz     (3D float32 tensors X_train/X_val/X_test, targets, scaler stats)
  - dataset_metadata.json      (schema, feature names, split sizes, scaler params)
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
from openpyxl import load_workbook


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


def _load_workbook_rows(excel_path: Path) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Read Rounds and Live_Ticks sheets into lists of dicts."""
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


def _aggregate_ticks_by_round(ticks: List[Dict[str, Any]]) -> Dict[int, Dict[str, float]]:
    """
    Compute rich intra-round trajectory and bettor/cashout dynamics from Live_Ticks:
      - duration, tick count, mean/max multiplier growth rate, time to 2.0x
      - start vs. end bettors (cashouts delta & cashout ratio)
      - start vs. end bet amount (delta)
    """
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
        bet_amts = [_safe_float(t.get("Bet Amount")) for t in r_ticks]

        valid_bettors = [b for b in bettors if not math.isnan(b)]
        valid_amts = [a for a in bet_amts if not math.isnan(a)]

        duration = 0.0
        if len(valid_times) >= 2:
            duration = max(0.0, (valid_times[-1] - valid_times[0]).total_seconds())

        inter_gap = np.nan
        if prev_end_ts is not None and valid_times:
            inter_gap = max(0.0, (valid_times[0] - prev_end_ts).total_seconds())
        if valid_times:
            prev_end_ts = valid_times[-1]

        # Velocity (dM/dt) and time to 2.00x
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
        b_cashout_ratio = (b_delta / max(1.0, b_start)) if not math.isnan(b_delta) else np.nan

        a_start = valid_amts[0] if valid_amts else np.nan
        a_end = valid_amts[-1] if valid_amts else np.nan
        a_delta = (a_start - a_end) if (not math.isnan(a_start) and not math.isnan(a_end)) else np.nan

        stats[rnum] = {
            "round_duration_sec": duration,
            "tick_count": float(len(r_ticks)),
            "growth_rate_mean": float(np.mean(rates)) if rates else 0.0,
            "growth_rate_max": float(np.max(rates)) if rates else 0.0,
            "time_to_2x_sec": time_to_2x,
            "inter_round_gap_sec": inter_gap if not math.isnan(inter_gap) else 0.0,
            "bettors_start": b_start,
            "bettors_end": b_end,
            "bettors_delta": b_delta,
            "bettors_cashout_ratio": b_cashout_ratio,
            "bet_amount_start": a_start,
            "bet_amount_end": a_end,
            "bet_amount_delta": a_delta,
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
) -> Tuple[List[str], List[Dict[str, Any]]]:
    """
    Build strictly causal per-round feature rows for supervised prediction of round (i + 1).
    Row i uses ONLY information known up to and including round i, and targets round (i + 1).
    """
    tick_stats = _aggregate_ticks_by_round(ticks)

    mults: List[float] = []
    log_mults: List[float] = []
    tiers: List[int] = []
    bettors_hist: List[float] = []
    amt_hist: List[float] = []
    parsed_rounds: List[Dict[str, Any]] = []

    for r in rounds:
        val = _safe_float(r.get("Result Value", r.get("Result")))
        if math.isnan(val) or val < 1.0:
            continue
        parsed_rounds.append(r)
        mults.append(val)
        log_mults.append(math.log1p(val))
        tiers.append(_color_tier(val))

        rnum = _safe_int(r.get("Round #"), default=-1)
        ts_info = tick_stats.get(rnum, {})
        b_val = _safe_float(r.get("Bettors"))
        if math.isnan(b_val):
            b_val = ts_info.get("bettors_start", np.nan)
        a_val = _safe_float(r.get("Bet Amount"))
        if math.isnan(a_val):
            a_val = ts_info.get("bet_amount_start", np.nan)
        bettors_hist.append(b_val)
        amt_hist.append(a_val)

    n = len(parsed_rounds)
    if n < 2:
        return [], []

    ewma_m = mults[0]
    ewma_lm = log_mults[0]
    alpha = 0.30

    streak_below_2 = 0
    streak_above_2 = 0
    rounds_since_5 = 0
    rounds_since_10 = 0
    rounds_since_50 = 0

    rows_out: List[Dict[str, Any]] = []

    for i in range(n - 1):  # Last row has no next-round target
        r = parsed_rounds[i]
        m = mults[i]
        lm = log_mults[i]
        rnum = _safe_int(r.get("Round #"), default=i + 1)
        ts_info = tick_stats.get(rnum, {})

        # Update streaks & gaps using round i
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

        # Lags 1..10
        for lag in range(1, NUM_LAGS + 1):
            idx = i - lag
            feat[f"mult_lag_{lag}"] = round(mults[idx], 4) if idx >= 0 else np.nan
            feat[f"log_mult_lag_{lag}"] = round(log_mults[idx], 6) if idx >= 0 else np.nan
            if lag <= 7:
                feat[f"color_lag_{lag}"] = tiers[idx] if idx >= 0 else -1

        # Momentum / shock
        feat["diff_lag0_lag1"] = round(m - mults[i - 1], 4) if i >= 1 else 0.0
        feat["log_diff_lag0_lag1"] = round(lm - log_mults[i - 1], 6) if i >= 1 else 0.0

        # Multi-window rolling stats (including 7=strip and 26=expanded grid)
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

        # Bettors & Bet Amount / Cashout dynamics
        b_cur = bettors_hist[i]
        a_cur = amt_hist[i]
        b_win = [x for x in bettors_hist[max(0, i - 4) : i + 1] if not math.isnan(x)]
        a_win = [x for x in amt_hist[max(0, i - 4) : i + 1] if not math.isnan(x)]

        b_mean5 = float(np.mean(b_win)) if b_win else np.nan
        b_std5 = float(np.std(b_win)) if b_win else np.nan
        a_mean5 = float(np.mean(a_win)) if a_win else np.nan
        a_std5 = float(np.std(a_win)) if a_win else np.nan

        feat["bettors_count"] = b_cur
        feat["bettors_start"] = ts_info.get("bettors_start", b_cur)
        feat["bettors_end"] = ts_info.get("bettors_end", b_cur)
        feat["bettors_delta"] = ts_info.get("bettors_delta", 0.0)
        feat["bettors_cashout_ratio"] = ts_info.get("bettors_cashout_ratio", 0.0)
        feat["bettors_roll_mean_5"] = round(b_mean5, 3) if not math.isnan(b_mean5) else np.nan
        feat["bettors_zscore_5"] = (
            round((b_cur - b_mean5) / max(b_std5, 1e-6), 4)
            if (not math.isnan(b_cur) and not math.isnan(b_mean5) and not math.isnan(b_std5))
            else 0.0
        )

        feat["bet_amount"] = a_cur
        feat["bet_amount_start"] = ts_info.get("bet_amount_start", a_cur)
        feat["bet_amount_end"] = ts_info.get("bet_amount_end", a_cur)
        feat["bet_amount_delta"] = ts_info.get("bet_amount_delta", 0.0)
        feat["bet_amount_roll_mean_5"] = round(a_mean5, 3) if not math.isnan(a_mean5) else np.nan
        feat["bet_amount_zscore_5"] = (
            round((a_cur - a_mean5) / max(a_std5, 1e-6), 4)
            if (not math.isnan(a_cur) and not math.isnan(a_mean5) and not math.isnan(a_std5))
            else 0.0
        )
        feat["avg_bet_per_bettor"] = (
            round(a_cur / max(1.0, b_cur), 4)
            if (not math.isnan(a_cur) and not math.isnan(b_cur))
            else np.nan
        )

        # Live Multiplier trajectory features
        feat["round_duration_sec"] = round(ts_info.get("round_duration_sec", 0.0), 4)
        feat["tick_count"] = ts_info.get("tick_count", 0.0)
        feat["growth_rate_mean"] = round(ts_info.get("growth_rate_mean", 0.0), 4)
        feat["growth_rate_max"] = round(ts_info.get("growth_rate_max", 0.0), 4)
        feat["time_to_2x_sec"] = round(ts_info.get("time_to_2x_sec", -1.0), 4)
        feat["inter_round_gap_sec"] = round(ts_info.get("inter_round_gap_sec", 0.0), 4)

        # Cyclical time features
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

        # Data quality flags
        feat["ocr_conf"] = _safe_float(r.get("OCR Conf"), default=0.0)
        feat["crossval_match"] = 1 if str(r.get("Cross-Val", "")).strip() == "MATCH" else 0
        feat["color_check_ok"] = 1 if str(r.get("Color Check", "")).strip() in ("OK", "BOUNDARY_OK") else 0

        # Supervised Targets (next round i + 1)
        next_m = mults[i + 1]
        feat["target_next_mult"] = round(next_m, 4)
        feat["target_next_log_mult"] = round(math.log1p(next_m), 6)
        feat["target_next_above_2x"] = 1 if next_m >= 2.0 else 0
        feat["target_next_color_class"] = _color_tier(next_m)

        rows_out.append(feat)

    # Assign chronological train/val/test split (70% / 15% / 15%)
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
    return feature_cols, rows_out


def export_ml_datasets(
    excel_path: Path,
    out_dir: Path,
    seq_len: int = 14,
) -> Dict[str, Any]:
    """
    Generate XGBoost CSV + CNN-BiLSTM NPZ sequence tensors + metadata JSON into out_dir.
    Returns summary dict (or {"status": "skipped", ...} if fewer than 2 rounds exist).
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    if not excel_path.exists():
        return {"status": "skipped", "reason": f"{excel_path} not found"}

    rounds, ticks = _load_workbook_rows(excel_path)
    feature_cols, rows = build_feature_table(rounds, ticks)
    if not rows:
        return {"status": "skipped", "reason": "Need at least 2 logged rounds to build ML datasets"}

    # 1. Export XGBoost Tabular Dataset (CSV; XGBoost handles NaN natively!)
    xgb_csv = out_dir / "xgboost_dataset.csv"
    all_headers = list(rows[0].keys())
    tmp_csv = xgb_csv.with_suffix(".csv.tmp")
    with tmp_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=all_headers)
        writer.writeheader()
        for row in rows:
            clean_row = {
                k: ("" if (isinstance(v, float) and math.isnan(v)) else v)
                for k, v in row.items()
            }
            writer.writerow(clean_row)
    tmp_csv.replace(xgb_csv)

    # 2. Export CNN-BiLSTM 3D Sequence Dataset (NPZ with train-only StandardScaler)
    n_rows = len(rows)
    n_feat = len(feature_cols)
    raw_mat = np.zeros((n_rows, n_feat), dtype=np.float32)
    for r_idx, row in enumerate(rows):
        for c_idx, col in enumerate(feature_cols):
            val = row[col]
            raw_mat[r_idx, c_idx] = np.nan if val is None else float(val)

    # Fit imputation medians + scaler ONLY on training split (zero leakage)
    train_mask = np.array([r["split"] == "train" for r in rows], dtype=bool)
    train_mat = raw_mat[train_mask] if np.any(train_mask) else raw_mat

    col_medians = np.nanmedian(train_mat, axis=0)
    col_medians = np.where(np.isnan(col_medians), 0.0, col_medians).astype(np.float32)

    nan_inds = np.where(np.isnan(raw_mat))
    raw_mat[nan_inds] = np.take(col_medians, nan_inds[1])

    train_filled = raw_mat[train_mask] if np.any(train_mask) else raw_mat
    scaler_mean = np.mean(train_filled, axis=0).astype(np.float32)
    scaler_std = np.std(train_filled, axis=0).astype(np.float32)
    scaler_std = np.where(scaler_std < 1e-6, 1.0, scaler_std).astype(np.float32)

    scaled_mat = (raw_mat - scaler_mean) / scaler_std

    eff_seq_len = min(seq_len, n_rows)
    x_seqs: List[np.ndarray] = []
    y_reg: List[float] = []
    y_log: List[float] = []
    y_bin: List[int] = []
    y_cls: List[int] = []
    seq_splits: List[str] = []

    for end_idx in range(eff_seq_len - 1, n_rows):
        start_idx = end_idx - eff_seq_len + 1
        x_seqs.append(scaled_mat[start_idx : end_idx + 1])
        y_reg.append(float(rows[end_idx]["target_next_mult"]))
        y_log.append(float(rows[end_idx]["target_next_log_mult"]))
        y_bin.append(int(rows[end_idx]["target_next_above_2x"]))
        y_cls.append(int(rows[end_idx]["target_next_color_class"]))
        seq_splits.append(str(rows[end_idx]["split"]))

    X_all = np.stack(x_seqs, axis=0).astype(np.float32)
    y_reg_arr = np.array(y_reg, dtype=np.float32)
    y_log_arr = np.array(y_log, dtype=np.float32)
    y_bin_arr = np.array(y_bin, dtype=np.int64)
    y_cls_arr = np.array(y_cls, dtype=np.int64)
    splits_arr = np.array(seq_splits)

    tr = splits_arr == "train"
    va = splits_arr == "val"
    te = splits_arr == "test"

    npz_path = out_dir / "cnn_bilstm_dataset.npz"
    np.savez_compressed(
        npz_path,
        X_all=X_all,
        y_reg_all=y_reg_arr,
        y_log_all=y_log_arr,
        y_bin_all=y_bin_arr,
        y_cls_all=y_cls_arr,
        X_train=X_all[tr],
        y_reg_train=y_reg_arr[tr],
        y_log_train=y_log_arr[tr],
        y_bin_train=y_bin_arr[tr],
        y_cls_train=y_cls_arr[tr],
        X_val=X_all[va],
        y_reg_val=y_reg_arr[va],
        y_log_val=y_log_arr[va],
        y_bin_val=y_bin_arr[va],
        y_cls_val=y_cls_arr[va],
        X_test=X_all[te],
        y_reg_test=y_reg_arr[te],
        y_log_test=y_log_arr[te],
        y_bin_test=y_bin_arr[te],
        y_cls_test=y_cls_arr[te],
        feature_names=np.array(feature_cols),
        scaler_mean=scaler_mean,
        scaler_std=scaler_std,
        col_medians=col_medians,
    )

    # 3. Export Metadata JSON
    meta = {
        "generated_at": dt.datetime.now().isoformat(timespec="seconds"),
        "source_excel": str(excel_path),
        "num_tabular_rows": n_rows,
        "num_features": n_feat,
        "feature_names": feature_cols,
        "targets": {
            "target_next_mult": "Next round crash multiplier (regression)",
            "target_next_log_mult": "log1p(next crash multiplier) (recommended regression target)",
            "target_next_above_2x": "Binary classification: 1 if next >= 2.00x else 0",
            "target_next_color_class": "4-class tier: 0=<2x amber, 1=2-5x red, 2=5-10x blue, 3=>=10x green",
        },
        "cnn_bilstm": {
            "file": str(npz_path.name),
            "requested_seq_len": seq_len,
            "effective_seq_len": eff_seq_len,
            "tensor_shape": list(X_all.shape),
            "splits": {
                "train": int(np.sum(tr)),
                "val": int(np.sum(va)),
                "test": int(np.sum(te)),
            },
        },
        "xgboost": {
            "file": str(xgb_csv.name),
            "splits": {
                "train": int(sum(1 for r in rows if r["split"] == "train")),
                "val": int(sum(1 for r in rows if r["split"] == "val")),
                "test": int(sum(1 for r in rows if r["split"] == "test")),
            },
        },
    }
    meta_path = out_dir / "dataset_metadata.json"
    meta_path.write_text(json.dumps(meta, indent=2), encoding="utf-8")

    return {
        "status": "ok",
        "xgboost_csv": str(xgb_csv),
        "cnn_bilstm_npz": str(npz_path),
        "metadata_json": str(meta_path),
        "tabular_rows": n_rows,
        "sequence_shape": tuple(X_all.shape),
        "num_features": n_feat,
    }


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Build XGBoost (CSV) and CNN-BiLSTM (3D NPZ) datasets from crash_logger.xlsx."
    )
    default_dir = Path(".") if Path.cwd().name.lower() == "data" else Path("data")
    parser.add_argument(
        "--input",
        type=Path,
        default=default_dir / "crash_logger.xlsx",
        help="Path to crash_logger.xlsx",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=default_dir,
        help="Output directory for ML datasets (default: data/)",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=14,
        help="Sequence window length for CNN-BiLSTM 3D tensors (default: 14)",
    )
    args = parser.parse_args(argv)
    summary = export_ml_datasets(args.input, args.out_dir, seq_len=args.seq_len)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())