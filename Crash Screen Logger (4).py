#!/usr/bin/env python3
"""
Production-quality Windows OCR screen-reading logger for crash-style game graphs.

Reads values continuously from fixed screen regions and prepares ML datasets:
  1. LIVE MULTIPLIER (e.g., 1.16x, 603.54x) at >= 5 reads/sec even on CPU
  2. BETTORS COUNT (integer next to ticket/players icon at bottom-left; collapsed only)
  3. CASHOUTS / BET AMOUNT (integer next to coins icon at bottom-right; collapsed only)
  4. RESULTS HISTORY (colored chips strip/grid; diffed to log new rounds once)

Key Features:
  - Region-only mss screen capture (never captures full screen during logging)
  - White-text low-saturation HSV mask for bettors & cashouts/bet-amount to completely
    eliminate amber/orange graph bar interference behind the bottom pills
  - Tight foreground auto-crop + height-capped upscale + pixel-diff gating for >= 5 FPS on CPU
  - Per-region EasyOCR allowlists, multi-variant confidence voting, strict regex parsing,
    OCR error repair, missing-decimal recovery, and merged-chip splitting
  - Temporal consensus (N consecutive frames) & monotonic live-multiplier guard
  - Cross-validation: crash vs. newest history chip, HSV chip-color second opinion
    (with 15% boundary tolerance), and fuzzy "Results" label check (>= 0.80)
  - Full history printout + Excel snapshot + [HISTORY INIT] re-activation every 7 rounds
  - Automatic XGBoost (CSV) and CNN-BiLSTM (3D NPZ) dataset export into data/
  - Interactive --calibrate mode (cv2.selectROI) and --debug-rois visual inspection
"""

from __future__ import annotations

import argparse
import atexit
import csv
import collections
import dataclasses
import datetime as dt
import difflib
import json
import math
import os
import re
import signal
import sys
import time
import warnings
from pathlib import Path
from typing import Any, Callable, Deque, Dict, List, Optional, Sequence, Tuple

warnings.filterwarnings("ignore", message=".*quantize_per_tensor.*", category=UserWarning)
warnings.filterwarnings("ignore", message=".*pin_memory.*", category=UserWarning)

import cv2
import numpy as np
from colorama import Fore, Style, init as colorama_init
from openpyxl import Workbook, load_workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter

try:
    import mss
except ImportError:
    mss = None  # type: ignore

try:
    import easyocr
except ImportError:
    easyocr = None  # type: ignore

try:
    import torch
except ImportError:
    torch = None  # type: ignore

# Import companion ML dataset builder (works whether placed inside data/ or project root)
try:
    from dataset_builder import export_ml_datasets
except ImportError:
    sys.path.insert(0, str(Path(__file__).resolve().parent))
    from dataset_builder import export_ml_datasets


# ---------------------------------------------------------------------------
# Constants & Strict Regex Patterns
# ---------------------------------------------------------------------------

MULTIPLIER_RE = re.compile(r"^\d+\.\d{2}x$")
BETTORS_RE = re.compile(r"^\d{1,6}$")
BET_AMOUNT_RE = re.compile(r"^\d{1,12}$")
MISSING_DEC_RE = re.compile(r"^(\d+)(\d{2})x$")

ALLOWLIST_MULTIPLIER = "0123456789.xX"
ALLOWLIST_BETTORS = "0123456789"
ALLOWLIST_BET_AMOUNT = "0123456789 ,"
ALLOWLIST_LABEL = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz"

COLOR_BOUNDARIES = (2.0, 5.0, 10.0)
COLOR_BOUNDARY_TOLERANCE = 0.15


def resolve_default_data_dir() -> Path:
    """
    Use current directory if already running inside a 'data' folder,
    otherwise default to './data' so files never nest as data/data/.
    """
    cwd = Path.cwd()
    script_dir = Path(__file__).resolve().parent
    if cwd.name.lower() == "data":
        return cwd
    if script_dir.name.lower() == "data":
        return script_dir
    return cwd / "data"


def _create_mss() -> Any:
    """Use mss.MSS() on newer mss versions to avoid DeprecationWarning."""
    if mss is None:
        raise RuntimeError("mss is not installed. Run: pip install -r requirements.txt")
    mss_cls = getattr(mss, "MSS", None)
    return mss_cls() if mss_cls is not None else mss.mss()


# ---------------------------------------------------------------------------
# Data Models & Default Profiles (1917x1078, browser on right x=1105..1917)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class RegionBox:
    """Absolute screen bounding box compatible with mss."""
    left: int
    top: int
    width: int
    height: int

    def to_mss(self) -> Dict[str, int]:
        return {
            "left": int(self.left),
            "top": int(self.top),
            "width": int(self.width),
            "height": int(self.height),
        }

    def to_dict(self) -> Dict[str, int]:
        return self.to_mss()

    @classmethod
    def from_dict(cls, data: Optional[Dict[str, Any]]) -> Optional["RegionBox"]:
        if not data:
            return None
        return cls(
            left=int(data["left"]),
            top=int(data["top"]),
            width=int(data["width"]),
            height=int(data["height"]),
        )


@dataclasses.dataclass
class ProfileConfig:
    name: str
    panel_state: str  # "collapsed" or "expanded"
    newest_position: str  # "first" (left / top-left) or "last" (right / bottom-right)
    multiplier: RegionBox
    bettors: Optional[RegionBox]
    bet_amount: Optional[RegionBox]
    results_history: RegionBox
    results_label: Optional[RegionBox]

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "panel_state": self.panel_state,
            "newest_position": self.newest_position,
            "multiplier": self.multiplier.to_dict(),
            "bettors": self.bettors.to_dict() if self.bettors else None,
            "bet_amount": self.bet_amount.to_dict() if self.bet_amount else None,
            "results_history": self.results_history.to_dict(),
            "results_label": self.results_label.to_dict() if self.results_label else None,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "ProfileConfig":
        return cls(
            name=str(data["name"]),
            panel_state=str(data.get("panel_state", "collapsed")),
            newest_position=str(data.get("newest_position", "first")),
            multiplier=RegionBox.from_dict(data["multiplier"]),  # type: ignore[arg-type]
            bettors=RegionBox.from_dict(data.get("bettors")),
            bet_amount=RegionBox.from_dict(data.get("bet_amount")),
            results_history=RegionBox.from_dict(data["results_history"]),  # type: ignore[arg-type]
            results_label=RegionBox.from_dict(data.get("results_label")),
        )


def default_config_dict() -> Dict[str, Any]:
    """
    Default configuration tuned for a ~1917x1078 Windows screen with the game
    docked on the right side (x = 1105..1917). Run --calibrate to fine-tune.
    """
    return {
        "screen_reference": {"width": 1917, "height": 1078, "window_x_start": 1105},
        "ocr": {
            "use_gpu": "auto",
            "upscale_factor": 3.5,
            "max_single_height_px": 72,
            "max_history_height_px": 110,
            "border_px": 16,
            "fast_accept_confidence": 0.80,
            "use_recognize_fast_path": True,
            "min_confidence": 0.35,
            "preprocess_variants": {
                "multiplier": ["hsv_v_otsu", "hsv_v_clahe", "hsv_v_adaptive", "hsv_v_otsu_inv"],
                "bettors": ["white_text_otsu", "white_text_inv", "hsv_v_otsu", "hsv_v_clahe"],
                "bet_amount": ["white_text_otsu", "white_text_inv", "hsv_v_otsu", "hsv_v_clahe"],
                "results_history": ["hsv_v_clahe", "hsv_v_otsu", "hsv_v_adaptive", "hsv_v_otsu_inv"],
                "results_label": ["hsv_v_otsu", "hsv_v_clahe", "hsv_v_adaptive"],
            },
        },
        "timing": {
            "multiplier_target_hz": 8.0,
            "secondary_poll_interval_sec": 0.45,
            "post_crash_history_poll_sec": 0.25,
            "post_crash_window_sec": 4.0,
            "pixel_diff_skip_threshold": 1.2,
            "secondary_pixel_diff_threshold": 1.5,
            "excel_save_interval_sec": 3.0,
            "log_live_ticks": True,
        },
        "validation": {
            "consensus_frames": 3,
            "history_reinit_every_n_rounds": 7,
            "ml_seq_len": 14,
            "label_fuzzy_min": 0.80,
            "color_boundary_tolerance": 0.15,
            "multiplier_max_jump_ratio": 3.0,
            "multiplier_max_abs_jump_per_sec": 150.0,
            "multiplier_min_value": 1.00,
            "multiplier_max_value": 100000.0,
            "crash_red_min_ratio": 0.12,
        },
        "profiles": {
            "collapsed": {
                "name": "collapsed",
                "panel_state": "collapsed",
                "newest_position": "first",
                "multiplier": {"left": 1365, "top": 315, "width": 365, "height": 155},
                "bettors": {"left": 1280, "top": 550, "width": 66, "height": 32},
                "bet_amount": {"left": 1844, "top": 550, "width": 46, "height": 32},
                "results_history": {"left": 1205, "top": 632, "width": 605, "height": 42},
                "results_label": None,
            },
            "expanded": {
                "name": "expanded",
                "panel_state": "expanded",
                "newest_position": "first",
                "multiplier": {"left": 1365, "top": 315, "width": 365, "height": 155},
                "bettors": None,
                "bet_amount": None,
                "results_history": {"left": 1205, "top": 470, "width": 690, "height": 190},
                "results_label": {"left": 1480, "top": 660, "width": 150, "height": 38},
            },
        },
    }


def load_or_create_config(path: Path) -> Dict[str, Any]:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        cfg = default_config_dict()
        save_config(path, cfg)
        return cfg

    raw_text = path.read_text(encoding="utf-8").strip()
    if not raw_text:
        print(f"{Fore.YELLOW}[WARN]{Style.RESET_ALL} {path} is empty; regenerating default config.")
        cfg = default_config_dict()
        save_config(path, cfg)
        return cfg

    try:
        cfg = json.loads(raw_text)
        if not isinstance(cfg, dict):
            raise ValueError("Config root must be a JSON object")
    except (json.JSONDecodeError, ValueError) as exc:
        backup = path.with_suffix(path.suffix + ".bak")
        try:
            os.replace(path, backup)
            print(
                f"{Fore.YELLOW}[WARN]{Style.RESET_ALL} {path} is invalid JSON ({exc}); "
                f"backed up to {backup} and regenerated default config."
            )
        except OSError:
            print(
                f"{Fore.YELLOW}[WARN]{Style.RESET_ALL} {path} is invalid JSON ({exc}); "
                "regenerating default config."
            )
        cfg = default_config_dict()
        save_config(path, cfg)
        return cfg

    defaults = default_config_dict()
    for section, val in defaults.items():
        if section not in cfg:
            cfg[section] = val
        elif isinstance(val, dict) and isinstance(cfg[section], dict):
            for k, v in val.items():
                if k not in cfg[section]:
                    cfg[section][k] = v
                elif isinstance(v, dict) and isinstance(cfg[section][k], dict):
                    for sub_k, sub_v in v.items():
                        cfg[section][k].setdefault(sub_k, sub_v)
    return cfg


def save_config(path: Path, cfg: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=2)
    os.replace(tmp, path)


# ---------------------------------------------------------------------------
# A. Image Preprocessing Pipeline (White-Text Mask + Fast CPU Scaling)
# ---------------------------------------------------------------------------

def extract_hsv_v(bgr: np.ndarray) -> np.ndarray:
    """Return the HSV Value (brightest) channel as uint8."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    return hsv[:, :, 2]


def extract_white_text_mask(bgr: np.ndarray, min_v: int = 140, max_s: int = 75) -> np.ndarray:
    """
    Isolate pure white/light-gray UI digits (high Value, low Saturation) while
    completely erasing saturated amber/orange graph bars behind the bottom pills.
    """
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    s = hsv[:, :, 1]
    v = hsv[:, :, 2]
    mask = np.where((v >= min_v) & (s <= max_s), v, 0).astype(np.uint8)
    # Fallback if the digits are slightly dimmer than expected
    if int(np.count_nonzero(mask)) < 12:
        mask = np.where((v >= 100) & (s <= 95), v, 0).astype(np.uint8)
    return remove_left_edge_icon(mask)


def remove_left_edge_icon(mask: np.ndarray, min_gap_px: int = 2) -> np.ndarray:
    """
    Strip any white icon sliver touching the left border (x <= 1) when separated
    by a blank vertical gap from the digits to its right. Prevents '[coins] 0'
    from being misread as '10'.
    """
    if mask is None or mask.size == 0:
        return mask
    col_active = np.any(mask > 0, axis=0)
    if not col_active[0] and (len(col_active) < 2 or not col_active[1]):
        return mask
    # Find end of the left-border run
    w = len(col_active)
    idx = 0
    while idx < w and col_active[idx]:
        idx += 1
    # Count blank gap immediately after the left-border run
    gap_start = idx
    while idx < w and not col_active[idx]:
        idx += 1
    gap_len = idx - gap_start
    # If there is a real digit component to the right after a gap, erase the left sliver
    if gap_len >= min_gap_px and idx < w and np.any(col_active[idx:]):
        cleaned = mask.copy()
        cleaned[:, :gap_start] = 0
        return cleaned
    return mask


def strip_edge_noise_and_crop(gray: np.ndarray, pad: int = 5) -> np.ndarray:
    """
    Remove tiny single-pixel border artifacts and tightly crop around the main
    foreground text so EasyOCR sees clean, centered digits without icon bleed.
    """
    if gray.size == 0:
        return gray
    thresh_val = max(60, int(np.percentile(gray, 85) * 0.55))
    ys, xs = np.where(gray >= thresh_val)
    if len(xs) < 8 or len(ys) < 8:
        return gray
    h, w = gray.shape[:2]
    x1 = max(0, int(xs.min()) - pad)
    x2 = min(w, int(xs.max()) + pad + 1)
    y1 = max(0, int(ys.min()) - pad)
    y2 = min(h, int(ys.max()) + pad + 1)
    if (x2 - x1) < 6 or (y2 - y1) < 6:
        return gray
    return gray[y1:y2, x1:x2]


def compute_effective_scale(
    height: int,
    requested_scale: float,
    max_height_px: Optional[int],
) -> float:
    if height <= 0:
        return requested_scale
    if max_height_px is not None and height * requested_scale > max_height_px:
        return max(1.0, float(max_height_px) / float(height))
    return requested_scale


def upscale_and_pad(
    gray: np.ndarray,
    scale: float = 3.5,
    border_px: int = 16,
    border_value: int = 0,
) -> np.ndarray:
    if abs(scale - 1.0) > 1e-3:
        h, w = gray.shape[:2]
        new_w = max(1, int(round(w * scale)))
        new_h = max(1, int(round(h * scale)))
        gray = cv2.resize(gray, (new_w, new_h), interpolation=cv2.INTER_CUBIC)
    if border_px > 0:
        gray = cv2.copyMakeBorder(
            gray,
            border_px,
            border_px,
            border_px,
            border_px,
            cv2.BORDER_CONSTANT,
            value=border_value,
        )
    return gray


def preprocess_variant(
    bgr: np.ndarray,
    variant: str,
    scale: float = 3.5,
    border_px: int = 16,
    tight_crop: bool = False,
    max_height_px: Optional[int] = None,
) -> Tuple[np.ndarray, float]:
    """
    Generate a preprocessed grayscale/binary image for EasyOCR.
    Variants:
      - white_text_otsu: Low-saturation white-digit mask -> crop -> upscale -> Otsu (best for bettors/cashouts)
      - white_text_inv:  Low-saturation white-digit mask -> crop -> upscale -> inverted Otsu (black text on white)
      - hsv_v_otsu:      HSV V -> upscale -> border -> Otsu binary
      - hsv_v_otsu_inv:  HSV V -> upscale -> border -> inverted Otsu
      - hsv_v_adaptive:  HSV V -> upscale -> border -> adaptive Gaussian threshold
      - hsv_v_clahe:     HSV V -> CLAHE -> upscale -> border
      - hsv_v_raw:       HSV V -> upscale -> border
    """
    if variant in ("white_text_otsu", "white_text_inv"):
        base = extract_white_text_mask(bgr)
        if tight_crop:
            base = strip_edge_noise_and_crop(base)
        eff_scale = compute_effective_scale(base.shape[0], scale, max_height_px)
        up = upscale_and_pad(base, scale=eff_scale, border_px=border_px, border_value=0)
        blur = cv2.GaussianBlur(up, (3, 3), 0)
        flag = cv2.THRESH_BINARY if variant == "white_text_otsu" else cv2.THRESH_BINARY_INV
        _, binary = cv2.threshold(blur, 0, 255, flag + cv2.THRESH_OTSU)
        return binary, eff_scale

    v_chan = extract_hsv_v(bgr)
    if tight_crop:
        v_chan = strip_edge_noise_and_crop(v_chan)

    eff_scale = compute_effective_scale(v_chan.shape[0], scale, max_height_px)

    if variant == "hsv_v_clahe":
        clahe = cv2.createCLAHE(clipLimit=2.5, tileGridSize=(8, 8))
        enhanced = clahe.apply(v_chan)
        return upscale_and_pad(enhanced, scale=eff_scale, border_px=border_px, border_value=0), eff_scale

    if variant == "hsv_v_raw":
        return upscale_and_pad(v_chan, scale=eff_scale, border_px=border_px, border_value=0), eff_scale

    up = upscale_and_pad(v_chan, scale=eff_scale, border_px=border_px, border_value=0)
    blur = cv2.GaussianBlur(up, (3, 3), 0)

    if variant == "hsv_v_otsu":
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return binary, eff_scale

    if variant == "hsv_v_otsu_inv":
        _, binary = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
        return binary, eff_scale

    if variant == "hsv_v_adaptive":
        block_size = max(11, int(round(15 * (eff_scale / 3.0))) | 1)
        out = cv2.adaptiveThreshold(
            blur,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            block_size,
            -4,
        )
        return out, eff_scale

    raise ValueError(f"Unknown preprocessing variant: {variant}")


# ---------------------------------------------------------------------------
# B. Strict Parsing, OCR Error Repair, and Merged-Chip Splitting
# ---------------------------------------------------------------------------

_COMMON_DIGIT_MAP = str.maketrans({
    "O": "0",
    "o": "0",
    "Q": "0",
    "D": "0",
    "l": "1",
    "I": "1",
    "|": "1",
    "!": "1",
    "S": "5",
    "s": "5",
    "$": "5",
    "B": "8",
})


def normalize_multiplier_token(raw: str) -> str:
    cleaned = raw.strip().replace(" ", "").replace("\t", "")
    cleaned = cleaned.replace(",", ".")
    cleaned = cleaned.replace("X", "x").replace("*", "x").replace("×", "x")
    cleaned = cleaned.translate(_COMMON_DIGIT_MAP)
    cleaned = re.sub(r"^[^0-9]+|[^0-9x]+$", "", cleaned)

    if "." not in cleaned:
        m = MISSING_DEC_RE.match(cleaned)
        if m:
            cleaned = f"{m.group(1)}.{m.group(2)}x"

    cleaned = re.sub(r"\.{2,}", ".", cleaned)
    return cleaned


def split_merged_multiplier_tokens(raw: str) -> List[str]:
    if not raw or not raw.strip():
        return []
    pre = raw.replace("X", "x").replace("*", "x").replace("×", "x")
    parts = re.split(r"(?<=x)\s*", pre)
    tokens: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        for sub in p.split():
            if sub:
                tokens.append(sub)
    return tokens


def parse_multiplier(raw: str) -> Tuple[Optional[str], Optional[float]]:
    norm = normalize_multiplier_token(raw)
    if not MULTIPLIER_RE.match(norm):
        return None, None
    try:
        val = float(norm[:-1])
    except ValueError:
        return None, None
    if not math.isfinite(val) or val < 1.00:
        return None, None
    return f"{val:.2f}x", val


def parse_multiplier_list(raw: str) -> Tuple[List[Tuple[str, float]], List[str]]:
    accepted: List[Tuple[str, float]] = []
    rejected: List[str] = []
    for tok in split_merged_multiplier_tokens(raw):
        formatted, val = parse_multiplier(tok)
        if formatted is not None and val is not None:
            accepted.append((formatted, val))
        else:
            rejected.append(tok)
    return accepted, rejected


def parse_bettors(raw: str) -> Optional[int]:
    cleaned = raw.strip().replace(" ", "").replace(",", "")
    cleaned = cleaned.translate(_COMMON_DIGIT_MAP)
    if not BETTORS_RE.match(cleaned):
        return None
    return int(cleaned)


def parse_bet_amount(raw: str) -> Optional[int]:
    cleaned = raw.strip().replace(" ", "").replace(",", "")
    cleaned = cleaned.translate(_COMMON_DIGIT_MAP)
    if not BET_AMOUNT_RE.match(cleaned):
        return None
    return int(cleaned)


# ---------------------------------------------------------------------------
# D. Cross-Validation Helpers: Color, Crash Detection, Fuzzy Label, Diffing
# ---------------------------------------------------------------------------

def expected_chip_color(value: float) -> str:
    if value < 2.0:
        return "amber"
    if value < 5.0:
        return "red"
    if value < 10.0:
        return "blue"
    return "green"


def is_near_color_boundary(value: float, tolerance: float = COLOR_BOUNDARY_TOLERANCE) -> bool:
    for b in COLOR_BOUNDARIES:
        if abs(value - b) / b <= tolerance:
            return True
    return False


def classify_chip_hsv_color(bgr_crop: np.ndarray) -> Tuple[str, float]:
    if bgr_crop is None or bgr_crop.size == 0:
        return "unknown", -1.0

    hsv = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]

    fg_mask = (v >= 110) & (s >= 65)
    if int(np.count_nonzero(fg_mask)) < 8:
        fg_mask = (v >= 80) & (s >= 40)
    if int(np.count_nonzero(fg_mask)) < 5:
        return "unknown", -1.0

    hues = h[fg_mask].astype(np.float32)
    angles = hues * (2.0 * math.pi / 180.0)
    mean_angle = math.atan2(float(np.mean(np.sin(angles))), float(np.mean(np.cos(angles))))
    if mean_angle < 0:
        mean_angle += 2.0 * math.pi
    dom_hue = mean_angle * (180.0 / (2.0 * math.pi))

    if dom_hue <= 13.0 or dom_hue >= 165.0:
        return "red", dom_hue
    if 13.0 < dom_hue <= 38.0:
        return "amber", dom_hue
    if 38.0 < dom_hue <= 89.0:
        return "green", dom_hue
    if 89.0 < dom_hue <= 145.0:
        return "blue", dom_hue
    return "unknown", dom_hue


def validate_chip_color(
    value: float,
    detected_color: str,
    tolerance: float = COLOR_BOUNDARY_TOLERANCE,
) -> Tuple[str, str]:
    expected = expected_chip_color(value)
    if detected_color == "unknown":
        return "UNKNOWN", expected
    if detected_color == expected:
        return "OK", expected
    if is_near_color_boundary(value, tolerance=tolerance):
        return "BOUNDARY_OK", expected
    return "WARN", expected


def detect_crash_red_box(bgr_multiplier_roi: np.ndarray, min_ratio: float = 0.12) -> Tuple[bool, float]:
    if bgr_multiplier_roi is None or bgr_multiplier_roi.size == 0:
        return False, 0.0
    hsv = cv2.cvtColor(bgr_multiplier_roi, cv2.COLOR_BGR2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    red_hue = (h <= 12) | (h >= 168)
    dark_red_mask = red_hue & (s >= 70) & (v >= 35) & (v <= 200)
    ratio = float(np.count_nonzero(dark_red_mask)) / float(h.size)
    return ratio >= min_ratio, ratio


def fuzzy_match_results_label(text: str, target: str = "Results", min_ratio: float = 0.80) -> Tuple[bool, float]:
    cleaned = re.sub(r"[^A-Za-z]", "", text or "").lower()
    if not cleaned:
        return False, 0.0
    ratio = difflib.SequenceMatcher(None, cleaned, target.lower()).ratio()
    return ratio >= min_ratio, ratio


def diff_new_history_entries(
    prev_history: Sequence[str],
    curr_history: Sequence[str],
    newest_position: str = "first",
) -> List[str]:
    if not curr_history or not prev_history:
        return []
    if list(prev_history) == list(curr_history):
        return []

    n_curr = len(curr_history)
    n_prev = len(prev_history)
    max_shift = min(n_curr, 5)

    if newest_position == "first":
        for k in range(1, max_shift + 1):
            overlap = min(n_curr - k, n_prev)
            if overlap >= 2 and list(curr_history[k : k + overlap]) == list(prev_history[:overlap]):
                return list(reversed(curr_history[:k]))
        if n_curr >= 2 and n_prev >= 1 and curr_history[1] == prev_history[0]:
            return [curr_history[0]]
        return []

    for k in range(1, max_shift + 1):
        overlap = min(n_curr - k, n_prev)
        if overlap >= 2 and list(curr_history[:overlap]) == list(prev_history[n_prev - overlap :]):
            return list(curr_history[n_curr - k :])
    if n_curr >= 2 and n_prev >= 1 and curr_history[-2] == prev_history[-1]:
        return [curr_history[-1]]
    return []


# ---------------------------------------------------------------------------
# C. Temporal Consensus & Monotonic Live-Multiplier Guard
# ---------------------------------------------------------------------------

class TemporalConsensus:
    """Requires an identical value in N consecutive frames before accepting it."""

    def __init__(self, required_frames: int = 3) -> None:
        if required_frames < 1:
            raise ValueError("required_frames must be >= 1")
        self.required_frames = required_frames
        self._candidate: Any = None
        self._streak: int = 0
        self.confirmed: Any = None

    def update(self, value: Any) -> Tuple[Any, bool]:
        if value is None:
            self._candidate = None
            self._streak = 0
            return self.confirmed, False

        if value == self._candidate:
            self._streak += 1
        else:
            self._candidate = value
            self._streak = 1

        if self._streak >= self.required_frames:
            changed = value != self.confirmed
            self.confirmed = value
            return self.confirmed, changed

        return self.confirmed, False

    def reset(self, clear_confirmed: bool = False) -> None:
        self._candidate = None
        self._streak = 0
        if clear_confirmed:
            self.confirmed = None


class MultiplierTracker:
    """Tracks live multiplier during a round with monotonic & impossible-jump guards."""

    def __init__(
        self,
        max_jump_ratio: float = 3.0,
        max_abs_jump_per_sec: float = 150.0,
        min_value: float = 1.00,
        max_value: float = 100000.0,
    ) -> None:
        self.max_jump_ratio = max_jump_ratio
        self.max_abs_jump_per_sec = max_abs_jump_per_sec
        self.min_value = min_value
        self.max_value = max_value

        self.in_round: bool = False
        self.current_value: Optional[float] = None
        self.current_text: Optional[str] = None
        self.last_update_ts: float = 0.0
        self.last_crash_value: Optional[float] = None
        self.last_crash_text: Optional[str] = None
        self.round_number: int = 0
        self.pending_crossval: bool = False

    def feed_reading(
        self,
        formatted: Optional[str],
        value: Optional[float],
        is_crashed_red: bool,
        now_ts: float,
    ) -> Tuple[bool, str, bool]:
        crash_triggered = False

        if is_crashed_red:
            if value is not None and self._is_plausible_crash_value(value, now_ts):
                self.current_value = value
                self.current_text = formatted
                self.last_update_ts = now_ts

            if self.in_round:
                self.in_round = False
                self.last_crash_value = self.current_value
                self.last_crash_text = self.current_text
                self.pending_crossval = self.last_crash_text is not None
                crash_triggered = True
                return True, "CRASH_DETECTED", crash_triggered
            return True, "CRASH_HOLD", False

        if formatted is None or value is None:
            if self.in_round:
                self.in_round = False
                self.last_crash_value = self.current_value
                self.last_crash_text = self.current_text
                self.pending_crossval = self.last_crash_text is not None
                crash_triggered = True
                return False, "ROUND_ENDED_IDLE", crash_triggered
            return False, "IDLE_NO_MULTIPLIER", False

        if value < self.min_value or value > self.max_value:
            return False, f"OUT_OF_RANGE({value})", False

        if not self.in_round:
            self.in_round = True
            self.round_number += 1
            self.current_value = value
            self.current_text = formatted
            self.last_update_ts = now_ts
            return True, "ROUND_START", False

        assert self.current_value is not None
        if value < self.current_value:
            return False, f"DECREASE_REJECTED({self.current_value:.2f}->{value:.2f})", False

        dt_sec = max(0.05, now_ts - self.last_update_ts)
        ratio = value / max(self.current_value, 1.0)
        abs_delta = value - self.current_value
        max_allowed_abs = max(5.0, self.max_abs_jump_per_sec * dt_sec * max(1.0, self.current_value / 10.0))

        if ratio > self.max_jump_ratio and abs_delta > max_allowed_abs:
            return False, f"JUMP_REJECTED({self.current_value:.2f}->{value:.2f} in {dt_sec:.2f}s)", False

        self.current_value = value
        self.current_text = formatted
        self.last_update_ts = now_ts
        return True, "OK", False

    def _is_plausible_crash_value(self, value: float, now_ts: float) -> bool:
        if value < self.min_value or value > self.max_value:
            return False
        if self.current_value is None:
            return True
        if value < self.current_value:
            return False
        dt_sec = max(0.05, now_ts - self.last_update_ts)
        ratio = value / max(self.current_value, 1.0)
        abs_delta = value - self.current_value
        max_allowed_abs = max(5.0, self.max_abs_jump_per_sec * dt_sec * max(1.0, self.current_value / 10.0))
        return not (ratio > self.max_jump_ratio and abs_delta > max_allowed_abs)


# ---------------------------------------------------------------------------
# OCR Engine Wrapper (EasyOCR with White-Text Isolation & Multi-Variant Voting)
# ---------------------------------------------------------------------------

@dataclasses.dataclass
class ChipDetection:
    text: str
    value: float
    confidence: float
    color: str
    color_status: str
    expected_color: str
    cx: float
    cy: float
    variant: str


@dataclasses.dataclass
class SingleOCRResult:
    raw_text: str
    confidence: float
    variant: str


class EasyOCREngine:
    """Wraps EasyOCR with GPU auto-detection, fast recognize(), and multi-variant voting."""

    def __init__(
        self,
        ocr_cfg: Dict[str, Any],
        gpu_override: Optional[bool] = None,
        debug_dir: Optional[Path] = None,
    ) -> None:
        if easyocr is None:
            raise RuntimeError("easyocr is not installed. Run: pip install -r requirements.txt")

        use_gpu_cfg = ocr_cfg.get("use_gpu", "auto")
        if gpu_override is not None:
            self.use_gpu = gpu_override
        elif use_gpu_cfg == "auto":
            self.use_gpu = bool(torch is not None and torch.cuda.is_available())
        else:
            self.use_gpu = bool(use_gpu_cfg)

        self.scale = float(ocr_cfg.get("upscale_factor", 3.5))
        self.max_single_h = int(ocr_cfg.get("max_single_height_px", 72))
        self.max_history_h = int(ocr_cfg.get("max_history_height_px", 110))
        self.border_px = int(ocr_cfg.get("border_px", 16))
        self.fast_accept_conf = float(ocr_cfg.get("fast_accept_confidence", 0.80))
        self.use_recognize_fast_path = bool(ocr_cfg.get("use_recognize_fast_path", True))
        self.min_conf = float(ocr_cfg.get("min_confidence", 0.35))
        self.variants_map: Dict[str, List[str]] = ocr_cfg.get("preprocess_variants", {})
        self.debug_dir = debug_dir
        if self.debug_dir is not None:
            self.debug_dir.mkdir(parents=True, exist_ok=True)

        print(
            f"{Fore.CYAN}[INIT]{Style.RESET_ALL} Loading EasyOCR "
            f"(device={'CUDA GPU' if self.use_gpu else 'CPU'})..."
        )
        self.reader = easyocr.Reader(["en"], gpu=self.use_gpu, verbose=False)

    def _save_debug(self, region: str, raw_bgr: np.ndarray, proc_img: np.ndarray) -> None:
        if self.debug_dir is None:
            return
        cv2.imwrite(str(self.debug_dir / f"{region}_raw.png"), raw_bgr)
        cv2.imwrite(str(self.debug_dir / f"{region}_proc.png"), proc_img)

    def _read_single_image(
        self,
        img: np.ndarray,
        allowlist: str,
        use_recognize: bool,
    ) -> Tuple[str, float]:
        if use_recognize:
            results = self.reader.recognize(img, allowlist=allowlist, detail=1)
        else:
            results = self.reader.readtext(img, allowlist=allowlist, detail=1, paragraph=False)

        if not results:
            return "", 0.0

        ordered = sorted(results, key=lambda r: float(r[0][0][0]) if r[0] else 0.0)
        texts = [str(r[1]).strip() for r in ordered if str(r[1]).strip()]
        confs = [float(r[2]) for r in ordered if str(r[1]).strip()]
        if not texts:
            return "", 0.0
        return "".join(texts), float(sum(confs) / len(confs))

    def read_single_field(
        self,
        bgr: np.ndarray,
        region_name: str,
        allowlist: str,
        validator: Callable[[str], bool],
        fast_mode: bool = False,
    ) -> SingleOCRResult:
        variants = self.variants_map.get(region_name, ["hsv_v_otsu", "hsv_v_clahe"])
        best_valid: Optional[SingleOCRResult] = None
        best_raw: SingleOCRResult = SingleOCRResult("", 0.0, variants[0])
        best_proc: Optional[np.ndarray] = None

        active_variants = variants[:2] if (fast_mode and not self.use_gpu) else variants

        for variant in active_variants:
            proc, _eff_scale = preprocess_variant(
                bgr,
                variant,
                scale=self.scale,
                border_px=self.border_px,
                tight_crop=True,
                max_height_px=self.max_single_h,
            )
            use_rec = self.use_recognize_fast_path
            text, conf = self._read_single_image(proc, allowlist=allowlist, use_recognize=use_rec)

            # For bettors/bet_amount (fast_mode=False), always allow readtext() fallback
            # so any edge noise or icon sliver is ignored by text detection.
            if use_rec and (not fast_mode or self.use_gpu) and (not text or not validator(text) or conf < 0.75):
                t2, c2 = self._read_single_image(proc, allowlist=allowlist, use_recognize=False)
                if (validator(t2) and not validator(text)) or (validator(t2) and c2 > conf):
                    text, conf = t2, c2

            cand = SingleOCRResult(raw_text=text, confidence=conf, variant=variant)
            if conf > best_raw.confidence:
                best_raw = cand
                if best_valid is None:
                    best_proc = proc

            if text and conf >= self.min_conf and validator(text):
                if best_valid is None or conf > best_valid.confidence:
                    best_valid = cand
                    best_proc = proc
                if conf >= self.fast_accept_conf:
                    break

        if best_proc is not None:
            self._save_debug(region_name, bgr, best_proc)

        return best_valid if best_valid is not None else best_raw

    def read_results_chips(
        self,
        bgr: np.ndarray,
        color_tolerance: float = COLOR_BOUNDARY_TOLERANCE,
    ) -> Tuple[List[ChipDetection], List[Tuple[str, float, str]]]:
        variants = self.variants_map.get(
            "results_history", ["hsv_v_clahe", "hsv_v_otsu", "hsv_v_adaptive"]
        )
        best_chips: List[ChipDetection] = []
        best_rejected: List[Tuple[str, float, str]] = []
        best_score = -1.0
        best_proc: Optional[np.ndarray] = None

        h_orig, w_orig = bgr.shape[:2]

        for variant in variants:
            proc, eff_scale = preprocess_variant(
                bgr,
                variant,
                scale=self.scale,
                border_px=self.border_px,
                tight_crop=False,
                max_height_px=self.max_history_h,
            )
            raw_detections = self.reader.readtext(
                proc,
                allowlist=ALLOWLIST_MULTIPLIER,
                detail=1,
                paragraph=False,
                width_ths=0.35,
            )

            chips: List[ChipDetection] = []
            rejected: List[Tuple[str, float, str]] = []

            for bbox, raw_text, conf in raw_detections:
                conf_f = float(conf)
                if conf_f < self.min_conf:
                    rejected.append((str(raw_text), conf_f, variant))
                    continue

                accepted_pairs, rej_toks = parse_multiplier_list(str(raw_text))
                for rtok in rej_toks:
                    rejected.append((rtok, conf_f, variant))
                if not accepted_pairs:
                    continue

                xs = [pt[0] for pt in bbox]
                ys = [pt[1] for pt in bbox]
                x1 = max(0, int(round((min(xs) - self.border_px) / eff_scale)))
                y1 = max(0, int(round((min(ys) - self.border_px) / eff_scale)))
                x2 = min(w_orig, int(round((max(xs) - self.border_px) / eff_scale)))
                y2 = min(h_orig, int(round((max(ys) - self.border_px) / eff_scale)))

                n_sub = len(accepted_pairs)
                sub_w = max(1.0, (x2 - x1) / float(n_sub))
                cy = 0.5 * (y1 + y2)

                for i, (fmt_str, val) in enumerate(accepted_pairs):
                    sx1 = max(0, int(round(x1 + i * sub_w)))
                    sx2 = min(w_orig, int(round(x1 + (i + 1) * sub_w)))
                    crop = bgr[y1:y2, sx1:sx2]
                    det_color, _ = classify_chip_hsv_color(crop)
                    color_status, exp_color = validate_chip_color(val, det_color, tolerance=color_tolerance)
                    chips.append(
                        ChipDetection(
                            text=fmt_str,
                            value=val,
                            confidence=conf_f,
                            color=det_color,
                            color_status=color_status,
                            expected_color=exp_color,
                            cx=0.5 * (sx1 + sx2),
                            cy=cy,
                            variant=variant,
                        )
                    )

            avg_conf = sum(c.confidence for c in chips) / len(chips) if chips else 0.0
            score = len(chips) * 1.0 + avg_conf
            if score > best_score:
                best_score = score
                best_chips = chips
                best_rejected = rejected
                best_proc = proc

            if len(chips) >= 5 and avg_conf >= self.fast_accept_conf and len(rejected) <= 1:
                break

        if best_proc is not None:
            self._save_debug("results_history", bgr, best_proc)

        ordered = sort_chips_reading_order(best_chips)
        return ordered, best_rejected


def sort_chips_reading_order(chips: List[ChipDetection], row_tol_px: float = 16.0) -> List[ChipDetection]:
    if len(chips) <= 1:
        return list(chips)
    by_y = sorted(chips, key=lambda c: c.cy)
    rows: List[List[ChipDetection]] = []
    for chip in by_y:
        if not rows or abs(chip.cy - rows[-1][0].cy) > row_tol_px:
            rows.append([chip])
        else:
            rows[-1].append(chip)
    ordered: List[ChipDetection] = []
    for row in rows:
        row.sort(key=lambda c: c.cx)
        ordered.extend(row)
    return ordered


# ---------------------------------------------------------------------------
# Excel Logger (openpyxl with Atomic Crash-Safe Saves)
# ---------------------------------------------------------------------------

class ExcelLogger:
    """Maintains a structured .xlsx workbook with Rounds, Full_History, Live_Ticks, and Diagnostics."""

    ROUNDS_HEADERS = [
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
    HISTORY_HEADERS = [
        "Timestamp",
        "Total Logged Rounds",
        "Min",
        "Max",
        "Average",
        "Current Visible Strip",
        "Entire Session History",
    ]
    TICKS_HEADERS = [
        "Timestamp",
        "Round #",
        "Live Multiplier",
        "Numeric Value",
        "State",
        "Bettors",
        "Bet Amount",
        "OCR Conf",
        "Variant",
        "FPS",
    ]
    DIAG_HEADERS = [
        "Timestamp",
        "Region",
        "Raw OCR Text",
        "Reason",
        "OCR Conf",
        "Variant",
    ]

    def __init__(self, path: Path) -> None:
        self.path = path
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._rounds_wal = self.path.parent / "rounds_wal.csv"
        self._ticks_wal = self.path.parent / "ticks_wal.csv"
        self._dirty = False
        self._last_save_ts = time.monotonic()

        if self.path.exists():
            self.wb = load_workbook(self.path)
            self.ws_rounds = self._ensure_sheet("Rounds", self.ROUNDS_HEADERS)
            self.ws_history = self._ensure_sheet("Full_History", self.HISTORY_HEADERS)
            self.ws_ticks = self._ensure_sheet("Live_Ticks", self.TICKS_HEADERS)
            self.ws_diag = self._ensure_sheet("Diagnostics", self.DIAG_HEADERS)
        else:
            self.wb = Workbook()
            default_ws = self.wb.active
            default_ws.title = "Rounds"
            self.ws_rounds = self._setup_headers(default_ws, self.ROUNDS_HEADERS)
            self.ws_history = self._setup_headers(self.wb.create_sheet("Full_History"), self.HISTORY_HEADERS)
            self.ws_ticks = self._setup_headers(self.wb.create_sheet("Live_Ticks"), self.TICKS_HEADERS)
            self.ws_diag = self._setup_headers(self.wb.create_sheet("Diagnostics"), self.DIAG_HEADERS)
            self.save(force=True)

    def _ensure_sheet(self, title: str, headers: List[str]):
        if title in self.wb.sheetnames:
            return self.wb[title]
        ws = self.wb.create_sheet(title)
        return self._setup_headers(ws, headers)

    @staticmethod
    def _setup_headers(ws, headers: List[str]):
        header_fill = PatternFill(start_color="1F2937", end_color="1F2937", fill_type="solid")
        header_font = Font(name="Calibri", size=11, bold=True, color="FFFFFF")
        ws.append(headers)
        for col_idx, name in enumerate(headers, start=1):
            cell = ws.cell(row=1, column=col_idx)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center", vertical="center")
            ws.column_dimensions[get_column_letter(col_idx)].width = max(14, len(name) + 4)
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = f"A1:{get_column_letter(len(headers))}1"
        return ws

    @staticmethod
    def _append_wal(wal_path: Path, headers: List[str], row: List[Any]) -> None:
        is_new = not wal_path.exists() or wal_path.stat().st_size == 0
        with wal_path.open("a", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            if is_new:
                w.writerow(headers)
            w.writerow(row)
            f.flush()
            os.fsync(f.fileno())

    def log_round(
        self,
        round_num: int,
        result_text: str,
        result_val: float,
        last_live: Optional[str],
        crossval: str,
        bettors: Optional[int],
        bet_amount: Optional[int],
        chip_color: str,
        expected_color: str,
        color_status: str,
        conf: float,
        profile_name: str,
    ) -> None:
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        row = [
            ts,
            round_num,
            result_text,
            round(result_val, 2),
            last_live or "",
            crossval,
            bettors if bettors is not None else "",
            bet_amount if bet_amount is not None else "",
            chip_color,
            expected_color,
            color_status,
            round(conf, 3),
            profile_name,
        ]
        self._append_wal(self._rounds_wal, self.ROUNDS_HEADERS, row)
        self.ws_rounds.append(row)
        self._dirty = True
        self.save(force=True)

    def log_full_history_snapshot(
        self,
        all_results: Sequence[str],
        visible_strip: Sequence[str],
    ) -> None:
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        vals = [float(x[:-1]) for x in all_results if x.endswith("x")]
        min_v = round(min(vals), 2) if vals else 0.0
        max_v = round(max(vals), 2) if vals else 0.0
        avg_v = round(sum(vals) / len(vals), 2) if vals else 0.0
        self.ws_history.append([
            ts,
            len(all_results),
            min_v,
            max_v,
            avg_v,
            ", ".join(visible_strip),
            ", ".join(all_results),
        ])
        self._dirty = True
        self.save(force=True)

    def log_tick(
        self,
        round_num: int,
        mult_text: str,
        mult_val: float,
        state: str,
        bettors: Optional[int],
        bet_amount: Optional[int],
        conf: float,
        variant: str,
        fps: float,
    ) -> None:
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        row = [
            ts,
            round_num,
            mult_text,
            round(mult_val, 2),
            state,
            bettors if bettors is not None else "",
            bet_amount if bet_amount is not None else "",
            round(conf, 3),
            variant,
            round(fps, 1),
        ]
        self._append_wal(self._ticks_wal, self.TICKS_HEADERS, row)
        self.ws_ticks.append(row)
        self._dirty = True

    def log_rejection(
        self,
        region: str,
        raw_text: str,
        reason: str,
        conf: float,
        variant: str,
    ) -> None:
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]
        self.ws_diag.append([ts, region, raw_text, reason, round(conf, 3), variant])
        self._dirty = True

    def maybe_save(self, interval_sec: float = 10.0) -> None:
        if self._dirty and (time.monotonic() - self._last_save_ts) >= interval_sec:
            self.save(force=True)

    def save(self, force: bool = False) -> None:
        if not force and not self._dirty:
            return
        tmp_path = self.path.with_name(self.path.stem + ".tmp" + self.path.suffix)
        self.wb.save(tmp_path)
        try:
            os.replace(tmp_path, self.path)
        except PermissionError:
            # Target .xlsx is open/locked in Excel on Windows; save to autosave so zero data is lost
            autosave = self.path.with_name(self.path.stem + "_autosave" + self.path.suffix)
            os.replace(tmp_path, autosave)
        self._dirty = False
        self._last_save_ts = time.monotonic()


# ---------------------------------------------------------------------------
# Interactive Calibration Mode (cv2.selectROI)
# ---------------------------------------------------------------------------

def run_calibration(config_path: Path, profile_name: str) -> None:
    cfg = load_or_create_config(config_path)
    if profile_name not in cfg["profiles"]:
        raise ValueError(f"Unknown profile '{profile_name}'. Choose 'collapsed' or 'expanded'.")

    prof = cfg["profiles"][profile_name]
    panel_state = prof["panel_state"]

    print(f"\n{Fore.CYAN}=== CALIBRATION MODE ({profile_name.upper()} PROFILE) ==={Style.RESET_ALL}")
    print("IMPORTANT: For Bettors and Cashouts/Bet-Amount, draw tightly around the WHITE DIGITS ONLY (exclude the icon!).")
    input("Press ENTER to capture the screen and draw each ROI...")

    with _create_mss() as sct:
        mon = sct.monitors[1]
        raw = np.array(sct.grab(mon))
        screen_bgr = cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    x_offset = int(cfg.get("screen_reference", {}).get("window_x_start", 1105))
    x_offset = max(0, min(x_offset, screen_bgr.shape[1] - 400))
    crop_bgr = screen_bgr[:, x_offset:].copy()

    regions_to_select: List[Tuple[str, str]] = [
        ("multiplier", "Draw box around LIVE MULTIPLIER center box (ENTER to confirm)"),
    ]
    if panel_state == "collapsed":
        regions_to_select.append(
            ("bettors", "Draw tightly around BETTORS digits ONLY (bottom-left; EXCLUDE ticket icon!)")
        )
        regions_to_select.append(
            ("bet_amount", "Draw tightly around CASHOUTS / BET AMOUNT digits ONLY (bottom-right; EXCLUDE coins icon!)")
        )
    regions_to_select.append(
        ("results_history", "Draw box around RESULTS HISTORY chips (exclude clipped edge & history button)")
    )
    if panel_state == "expanded":
        regions_to_select.append(
            ("results_label", "Draw box around the 'Results' label underneath the expanded grid")
        )

    for idx, (key, prompt) in enumerate(regions_to_select, start=1):
        print(f"{Fore.YELLOW}[CALIBRATE {idx}/{len(regions_to_select)}]{Style.RESET_ALL} {prompt}")
        win_title = f"Calibrate [{profile_name}] - {key} (SPACE/ENTER confirm, C cancel)"
        cv2.namedWindow(win_title, cv2.WINDOW_NORMAL)
        x, y, w, h = cv2.selectROI(win_title, crop_bgr, showCrosshair=True, fromCenter=False)
        cv2.destroyWindow(win_title)

        if w > 0 and h > 0:
            abs_box = {
                "left": int(mon["left"] + x_offset + x),
                "top": int(mon["top"] + y),
                "width": int(w),
                "height": int(h),
            }
            prof[key] = abs_box
            print(f"  {Fore.GREEN}Saved {key}:{Style.RESET_ALL} {abs_box}")
        else:
            print(f"  {Fore.RED}Skipped {key} (keeping existing value).{Style.RESET_ALL}")

    if panel_state == "collapsed":
        prof["results_label"] = None
    else:
        prof["bettors"] = None
        prof["bet_amount"] = None

    cfg["profiles"][profile_name] = prof
    save_config(config_path, cfg)
    print(f"\n{Fore.GREEN}Calibration saved to {config_path.resolve()}{Style.RESET_ALL}")


# ---------------------------------------------------------------------------
# Main Production Screen-Reading Logger
# ---------------------------------------------------------------------------

def _colorama_for_chip(color_name: str) -> str:
    return {
        "amber": Fore.YELLOW,
        "red": Fore.RED,
        "blue": Fore.CYAN,
        "green": Fore.GREEN,
    }.get(color_name, Fore.WHITE)


class CrashScreenLogger:
    """Orchestrates capture, OCR, consensus, cross-validation, Excel logging, and ML dataset export."""

    def __init__(
        self,
        cfg: Dict[str, Any],
        profile_name: str,
        excel_path: Path,
        data_dir: Path,
        gpu_override: Optional[bool] = None,
        debug_rois: bool = False,
    ) -> None:
        if mss is None:
            raise RuntimeError("mss is not installed. Run: pip install -r requirements.txt")

        self.cfg = cfg
        self.data_dir = data_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.profile = ProfileConfig.from_dict(cfg["profiles"][profile_name])
        debug_dir = (self.data_dir / "debug_rois") if debug_rois else None
        self.ocr = EasyOCREngine(cfg["ocr"], gpu_override=gpu_override, debug_dir=debug_dir)
        self.excel = ExcelLogger(excel_path)

        val_cfg = cfg["validation"]
        timing_cfg = cfg["timing"]

        self.consensus_n = int(val_cfg.get("consensus_frames", 3))
        self.history_reinit_every = int(val_cfg.get("history_reinit_every_n_rounds", 7))
        self.ml_seq_len = int(val_cfg.get("ml_seq_len", 14))
        self.label_fuzzy_min = float(val_cfg.get("label_fuzzy_min", 0.80))
        self.color_tol = float(val_cfg.get("color_boundary_tolerance", 0.15))
        self.crash_red_min_ratio = float(val_cfg.get("crash_red_min_ratio", 0.12))

        self.mult_target_dt = 1.0 / max(5.0, float(timing_cfg.get("multiplier_target_hz", 8.0)))
        self.secondary_interval = float(timing_cfg.get("secondary_poll_interval_sec", 0.45))
        self.post_crash_interval = float(timing_cfg.get("post_crash_history_poll_sec", 0.25))
        self.post_crash_window = float(timing_cfg.get("post_crash_window_sec", 4.0))
        self.pixel_diff_skip = float(timing_cfg.get("pixel_diff_skip_threshold", 1.2))
        self.sec_pixel_diff = float(timing_cfg.get("secondary_pixel_diff_threshold", 1.5))
        self.excel_save_interval = float(timing_cfg.get("excel_save_interval_sec", 10.0))
        self.log_live_ticks = bool(timing_cfg.get("log_live_ticks", True))

        self.mult_tracker = MultiplierTracker(
            max_jump_ratio=float(val_cfg.get("multiplier_max_jump_ratio", 3.0)),
            max_abs_jump_per_sec=float(val_cfg.get("multiplier_max_abs_jump_per_sec", 150.0)),
            min_value=float(val_cfg.get("multiplier_min_value", 1.00)),
            max_value=float(val_cfg.get("multiplier_max_value", 100000.0)),
        )
        self.bettors_consensus = TemporalConsensus(required_frames=self.consensus_n)
        self.bet_amount_consensus = TemporalConsensus(required_frames=self.consensus_n)
        self.history_consensus = TemporalConsensus(required_frames=self.consensus_n)

        self.confirmed_history: List[str] = []
        self.all_logged_results: List[str] = []
        self._rounds_since_reinit: int = 0
        self._force_history_reinit: bool = False

        self.latest_chips_by_text: Dict[str, ChipDetection] = {}
        self.rejections: Dict[str, int] = collections.Counter()
        self.label_verified: bool = self.profile.results_label is None
        self.label_last_ratio: float = 1.0 if self.label_verified else 0.0

        self._prev_mult_gray: Optional[np.ndarray] = None
        self._cached_mult_ocr: Optional[SingleOCRResult] = None
        self._prev_bettors_mask: Optional[np.ndarray] = None
        self._prev_bet_amount_mask: Optional[np.ndarray] = None
        self._prev_history_gray: Optional[np.ndarray] = None
        self._history_needs_consensus_reads: int = self.consensus_n

        self._fps_window: Deque[float] = collections.deque(maxlen=30)
        self._last_secondary_ts: float = 0.0
        self._last_crash_ts: float = 0.0
        self._running = True
        self._shutdown_done = False

    def stop(self) -> None:
        self._running = False

    def shutdown_safely(self) -> None:
        """Idempotent zero-loss shutdown: flush Excel and export ready-to-train .xlsx datasets."""
        if self._shutdown_done:
            return
        self._shutdown_done = True
        self._running = False
        try:
            self.excel.save(force=True)
            print(
                f"\n\n{Fore.GREEN}[SAVED]{Style.RESET_ALL} Excel safely flushed to {self.excel.path.resolve()}. "
                f"Total rounds logged: {len(self.all_logged_results)} | Rejections: {dict(self.rejections)}"
            )
            self._export_datasets_quietly()
        except Exception as exc:
            print(f"\n{Fore.RED}[SHUTDOWN WARN]{Style.RESET_ALL} Error during final flush: {exc}")

    @staticmethod
    def _grab_bgr(sct: Any, box: RegionBox) -> np.ndarray:
        raw = np.array(sct.grab(box.to_mss()))
        return cv2.cvtColor(raw, cv2.COLOR_BGRA2BGR)

    @staticmethod
    def _pixels_changed(prev: Optional[np.ndarray], curr: np.ndarray, threshold: float) -> bool:
        if prev is None or prev.shape != curr.shape:
            return True
        diff = float(np.mean(np.abs(curr.astype(np.float32) - prev.astype(np.float32))))
        return diff >= threshold

    @staticmethod
    def _foreground_changed(prev: Optional[np.ndarray], curr: np.ndarray, min_changed_px: int = 4) -> bool:
        """Detect even a single-digit change in small counters (prevents stuck readings)."""
        if prev is None or prev.shape != curr.shape:
            return True
        changed = int(np.count_nonzero(np.abs(curr.astype(np.int16) - prev.astype(np.int16)) > 30))
        return changed >= min_changed_px

    def _current_fps(self) -> float:
        if len(self._fps_window) < 2:
            return 0.0
        span = self._fps_window[-1] - self._fps_window[0]
        return (len(self._fps_window) - 1) / span if span > 0 else 0.0

    def _export_datasets_quietly(self) -> None:
        self.excel.save(force=True)
        res = export_ml_datasets(self.excel.path, self.data_dir, seq_len=self.ml_seq_len)
        if res.get("status") == "ok":
            print(
                f"{Fore.GREEN}[ML DATASETS]{Style.RESET_ALL} Saved .xlsx datasets in {self.data_dir.resolve()} -> "
                f"XGBoost: {res['tabular_rows']} rows | "
                f"CNN-BiLSTM (.xlsx): train={res['sequence_shapes']['train']}, "
                f"val={res['sequence_shapes']['val']}, test={res['sequence_shapes']['test']}"
            )

    def _poll_multiplier(self, sct: Any, now_ts: float) -> None:
        bgr = self._grab_bgr(sct, self.profile.multiplier)
        is_red, _red_ratio = detect_crash_red_box(bgr, min_ratio=self.crash_red_min_ratio)

        gray = extract_hsv_v(bgr)
        if not self._pixels_changed(self._prev_mult_gray, gray, self.pixel_diff_skip) and self._cached_mult_ocr is not None:
            ocr_res = self._cached_mult_ocr
        else:
            ocr_res = self.ocr.read_single_field(
                bgr,
                region_name="multiplier",
                allowlist=ALLOWLIST_MULTIPLIER,
                validator=lambda s: parse_multiplier(s)[0] is not None,
                fast_mode=True,
            )
            self._prev_mult_gray = gray
            self._cached_mult_ocr = ocr_res

        fmt_str, val = parse_multiplier(ocr_res.raw_text)
        if ocr_res.raw_text and fmt_str is None and not is_red:
            if any(ch.isdigit() for ch in ocr_res.raw_text):
                self.rejections["multiplier"] += 1
                self.excel.log_rejection(
                    "multiplier", ocr_res.raw_text, "PARSE_FAIL", ocr_res.confidence, ocr_res.variant
                )

        accepted, reason, crash_triggered = self.mult_tracker.feed_reading(
            fmt_str, val, is_crashed_red=is_red, now_ts=now_ts
        )

        if not accepted and reason.startswith(("DECREASE_REJECTED", "JUMP_REJECTED", "OUT_OF_RANGE")):
            self.rejections["multiplier"] += 1
            self.excel.log_rejection(
                "multiplier", ocr_res.raw_text, reason, ocr_res.confidence, ocr_res.variant
            )
            self._prev_mult_gray = None

        self._fps_window.append(now_ts)
        fps = self._current_fps()

        if crash_triggered:
            self._last_crash_ts = now_ts
            self._history_needs_consensus_reads = self.consensus_n
            self._prev_history_gray = None
            print(
                f"\n{Fore.RED}{Style.BRIGHT}[CRASH]{Style.RESET_ALL} "
                f"Round #{self.mult_tracker.round_number} ended at "
                f"{Fore.RED}{self.mult_tracker.last_crash_text or 'UNKNOWN'}{Style.RESET_ALL} "
                f"(awaiting Results history cross-validation...)"
            )

        if accepted and fmt_str is not None and val is not None:
            state = "CRASHED" if is_red else "RUNNING"
            if self.log_live_ticks:
                self.excel.log_tick(
                    round_num=self.mult_tracker.round_number,
                    mult_text=fmt_str,
                    mult_val=val,
                    state=state,
                    bettors=self.bettors_consensus.confirmed,
                    bet_amount=self.bet_amount_consensus.confirmed,
                    conf=ocr_res.confidence,
                    variant=ocr_res.variant,
                    fps=fps,
                )

        live_disp = self.mult_tracker.current_text or "---"
        state_badge = (
            f"{Fore.RED}CRASH{Style.RESET_ALL}"
            if is_red
            else (f"{Fore.GREEN}LIVE {Style.RESET_ALL}" if self.mult_tracker.in_round else f"{Fore.WHITE}IDLE {Style.RESET_ALL}")
        )
        bettors_disp = (
            str(self.bettors_consensus.confirmed)
            if self.profile.bettors is not None and self.bettors_consensus.confirmed is not None
            else ("HIDDEN" if self.profile.bettors is None else "...")
        )
        bet_amt_disp = (
            f"{self.bet_amount_consensus.confirmed:,}"
            if self.profile.bet_amount is not None and self.bet_amount_consensus.confirmed is not None
            else ("HIDDEN" if self.profile.bet_amount is None else "...")
        )
        rej_total = sum(self.rejections.values())
        sys.stdout.write(
            f"\r[{state_badge}] Mult: {Style.BRIGHT}{live_disp:>8}{Style.RESET_ALL} | "
            f"Bettors: {bettors_disp:>5} | Cashout/Amt: {bet_amt_disp:>8} | "
            f"Logged: {len(self.all_logged_results):>3} | FPS: {fps:>4.1f} | Rej: {rej_total:<4}  "
        )
        sys.stdout.flush()

    def _emit_full_history_and_reinit(self) -> None:
        vals = [float(x[:-1]) for x in self.all_logged_results if x.endswith("x")]
        min_v = min(vals) if vals else 0.0
        max_v = max(vals) if vals else 0.0
        avg_v = (sum(vals) / len(vals)) if vals else 0.0

        print(
            f"\n{Fore.CYAN}{Style.BRIGHT}=== FULL HISTORY ({len(self.all_logged_results)} ROUNDS LOGGED) ==="
            f"{Style.RESET_ALL}"
        )
        print(f"  All Results: {', '.join(self.all_logged_results)}")
        print(f"  Visible Strip: {', '.join(self.confirmed_history)}")
        print(f"  Stats: min={min_v:.2f}x | max={max_v:.2f}x | avg={avg_v:.2f}x")
        print(
            f"{Fore.CYAN}[HISTORY RE-INIT]{Style.RESET_ALL} Triggered after {self.history_reinit_every} rounds; "
            "re-acquiring fresh baseline..."
        )

        self.excel.log_full_history_snapshot(self.all_logged_results, self.confirmed_history)
        self._export_datasets_quietly()

        self._rounds_since_reinit = 0
        self.confirmed_history = []
        self.history_consensus.reset(clear_confirmed=True)
        self._prev_history_gray = None
        self._history_needs_consensus_reads = self.consensus_n
        self._force_history_reinit = True

    def _poll_secondary_regions(self, sct: Any) -> None:
        # 1. Verify "Results" label if expanded profile
        if self.profile.results_label is not None:
            label_bgr = self._grab_bgr(sct, self.profile.results_label)
            label_res = self.ocr.read_single_field(
                label_bgr,
                region_name="results_label",
                allowlist=ALLOWLIST_LABEL,
                validator=lambda s: fuzzy_match_results_label(s, min_ratio=self.label_fuzzy_min)[0],
                fast_mode=True,
            )
            ok, ratio = fuzzy_match_results_label(label_res.raw_text, min_ratio=self.label_fuzzy_min)
            self.label_verified = ok
            self.label_last_ratio = ratio
            if not ok:
                self.rejections["results_label"] += 1
                print(
                    f"\n{Fore.YELLOW}[WARN]{Style.RESET_ALL} 'Results' label not verified "
                    f"(got '{label_res.raw_text}', similarity={ratio:.2f} < {self.label_fuzzy_min:.2f}). "
                    "Skipping history update until panel alignment is confirmed."
                )
                return

        # 2. Poll Bettors Count using white-text mask (eliminates amber graph-bar noise!)
        if self.profile.bettors is not None:
            bet_bgr = self._grab_bgr(sct, self.profile.bettors)
            bet_mask = extract_white_text_mask(bet_bgr)
            if self._foreground_changed(self._prev_bettors_mask, bet_mask) or self.bettors_consensus.confirmed is None:
                self._prev_bettors_mask = bet_mask
                bet_res = self.ocr.read_single_field(
                    bet_bgr,
                    region_name="bettors",
                    allowlist=ALLOWLIST_BETTORS,
                    validator=lambda s: parse_bettors(s) is not None,
                    fast_mode=False,
                )
                bet_val = parse_bettors(bet_res.raw_text)
                if bet_val is None:
                    if bet_res.raw_text:
                        self.rejections["bettors"] += 1
                        self.excel.log_rejection(
                            "bettors", bet_res.raw_text, "PARSE_FAIL", bet_res.confidence, bet_res.variant
                        )
                else:
                    confirmed_bet, changed = self.bettors_consensus.update(bet_val)
                    if changed:
                        print(f"\n{Fore.CYAN}[BETTORS]{Style.RESET_ALL} Confirmed bettors count: {confirmed_bet}")
            elif self.bettors_consensus._candidate is not None and self.bettors_consensus._streak < self.consensus_n:
                confirmed_bet, changed = self.bettors_consensus.update(self.bettors_consensus._candidate)
                if changed:
                    print(f"\n{Fore.CYAN}[BETTORS]{Style.RESET_ALL} Confirmed bettors count: {confirmed_bet}")

        # 3. Poll Cashouts / Bet Amount using white-text mask (eliminates amber graph-bar noise!)
        if self.profile.bet_amount is not None:
            amt_bgr = self._grab_bgr(sct, self.profile.bet_amount)
            amt_mask = extract_white_text_mask(amt_bgr)
            if self._foreground_changed(self._prev_bet_amount_mask, amt_mask) or self.bet_amount_consensus.confirmed is None:
                self._prev_bet_amount_mask = amt_mask
                amt_res = self.ocr.read_single_field(
                    amt_bgr,
                    region_name="bet_amount",
                    allowlist=ALLOWLIST_BET_AMOUNT,
                    validator=lambda s: parse_bet_amount(s) is not None,
                    fast_mode=False,
                )
                amt_val = parse_bet_amount(amt_res.raw_text)
                if amt_val is None:
                    if amt_res.raw_text:
                        self.rejections["bet_amount"] += 1
                        self.excel.log_rejection(
                            "bet_amount", amt_res.raw_text, "PARSE_FAIL", amt_res.confidence, amt_res.variant
                        )
                else:
                    confirmed_amt, changed = self.bet_amount_consensus.update(amt_val)
                    if changed:
                        print(f"\n{Fore.CYAN}[CASHOUT/AMT]{Style.RESET_ALL} Confirmed value: {confirmed_amt:,}")
            elif self.bet_amount_consensus._candidate is not None and self.bet_amount_consensus._streak < self.consensus_n:
                confirmed_amt, changed = self.bet_amount_consensus.update(self.bet_amount_consensus._candidate)
                if changed:
                    print(f"\n{Fore.CYAN}[CASHOUT/AMT]{Style.RESET_ALL} Confirmed value: {confirmed_amt:,}")

        # 4. Poll Results History
        hist_bgr = self._grab_bgr(sct, self.profile.results_history)
        hist_gray = extract_hsv_v(hist_bgr)
        hist_changed = self._pixels_changed(self._prev_history_gray, hist_gray, self.sec_pixel_diff)

        if hist_changed:
            self._prev_history_gray = hist_gray
            self._history_needs_consensus_reads = self.consensus_n

        if self._history_needs_consensus_reads <= 0 and self.confirmed_history:
            return

        chips, rejected = self.ocr.read_results_chips(hist_bgr, color_tolerance=self.color_tol)
        for raw_tok, conf, var in rejected:
            self.rejections["results_history"] += 1
            self.excel.log_rejection("results_history", raw_tok, "CHIP_PARSE_FAIL", conf, var)

        if not chips:
            return

        snapshot = tuple(c.text for c in chips)
        for c in chips:
            self.latest_chips_by_text[c.text] = c

        confirmed_snap, changed = self.history_consensus.update(snapshot)
        if self._history_needs_consensus_reads > 0:
            self._history_needs_consensus_reads -= 1

        if not changed or confirmed_snap is None:
            return

        curr_list = list(confirmed_snap)
        if not self.confirmed_history:
            self.confirmed_history = curr_list
            if not self.all_logged_results and not self._force_history_reinit:
                seeded = list(reversed(curr_list)) if self.profile.newest_position == "first" else list(curr_list)
                self.all_logged_results.extend(seeded)
            self._force_history_reinit = False
            print(
                f"\n{Fore.CYAN}[HISTORY INIT]{Style.RESET_ALL} Baseline ({len(curr_list)} chips, "
                f"newest={self.profile.newest_position}): {', '.join(curr_list)}"
            )
            return

        new_entries = diff_new_history_entries(
            self.confirmed_history,
            curr_list,
            newest_position=self.profile.newest_position,
        )
        self.confirmed_history = curr_list

        for idx, new_text in enumerate(new_entries):
            chip = self.latest_chips_by_text.get(new_text)
            val = chip.value if chip else float(new_text[:-1])
            det_color = chip.color if chip else "unknown"
            exp_color = chip.expected_color if chip else expected_chip_color(val)
            color_status = chip.color_status if chip else "UNKNOWN"
            conf = chip.confidence if chip else 0.0

            crossval = "NO_LIVE_REF"
            last_live = self.mult_tracker.last_crash_text
            if idx == len(new_entries) - 1 and self.mult_tracker.pending_crossval and last_live:
                if new_text == last_live:
                    crossval = "MATCH"
                else:
                    crossval = f"MISMATCH(live={last_live})"
                self.mult_tracker.pending_crossval = False

            self.all_logged_results.append(new_text)
            self._rounds_since_reinit += 1

            chip_ansi = _colorama_for_chip(exp_color)
            cv_ansi = Fore.GREEN if crossval == "MATCH" else (Fore.RED if crossval.startswith("MISMATCH") else Fore.WHITE)
            col_ansi = Fore.RED if color_status == "WARN" else Fore.GREEN

            print(
                f"\n{Fore.MAGENTA}[NEW RESULT]{Style.RESET_ALL} "
                f"{chip_ansi}{Style.BRIGHT}{new_text}{Style.RESET_ALL} | "
                f"Cross-Val: {cv_ansi}{crossval}{Style.RESET_ALL} | "
                f"Color: {det_color}/{exp_color} [{col_ansi}{color_status}{Style.RESET_ALL}] | "
                f"Bettors: {self.bettors_consensus.confirmed if self.profile.bettors else 'N/A'} | "
                f"Cashout/Amt: {self.bet_amount_consensus.confirmed if self.profile.bet_amount else 'N/A'} | "
                f"Conf: {conf:.2f}"
            )

            if color_status == "WARN":
                print(
                    f"{Fore.YELLOW}[COLOR WARN]{Style.RESET_ALL} Chip '{new_text}' detected as "
                    f"{det_color}, expected {exp_color} (outside +/-{int(self.color_tol * 100)}% boundary)."
                )

            self.excel.log_round(
                round_num=self.mult_tracker.round_number,
                result_text=new_text,
                result_val=val,
                last_live=last_live,
                crossval=crossval,
                bettors=self.bettors_consensus.confirmed if self.profile.bettors else None,
                bet_amount=self.bet_amount_consensus.confirmed if self.profile.bet_amount else None,
                chip_color=det_color,
                expected_color=exp_color,
                color_status=color_status,
                conf=conf,
                profile_name=self.profile.name,
            )

        if self.history_reinit_every > 0 and self._rounds_since_reinit >= self.history_reinit_every:
            self._emit_full_history_and_reinit()

    def run(self) -> None:
        print(
            f"\n{Fore.GREEN}{Style.BRIGHT}Starting Crash Screen Logger{Style.RESET_ALL} | "
            f"Profile: {Fore.CYAN}{self.profile.name}{Style.RESET_ALL} "
            f"(newest={self.profile.newest_position}, consensus={self.consensus_n}, "
            f"reinit_every={self.history_reinit_every}) | "
            f"Data Dir: {self.data_dir.resolve()}"
        )
        print("Press Ctrl+C to stop, flush Excel, and export XGBoost + CNN-BiLSTM datasets.\n")

        with _create_mss() as sct:
            while self._running:
                loop_start = time.monotonic()

                self._poll_multiplier(sct, loop_start)

                in_post_crash = (loop_start - self._last_crash_ts) <= self.post_crash_window
                sec_interval = self.post_crash_interval if in_post_crash else self.secondary_interval
                if (loop_start - self._last_secondary_ts) >= sec_interval:
                    self._poll_secondary_regions(sct)
                    self._last_secondary_ts = time.monotonic()

                self.excel.maybe_save(interval_sec=self.excel_save_interval)

                elapsed = time.monotonic() - loop_start
                sleep_time = self.mult_target_dt - elapsed
                if sleep_time > 0.002:
                    time.sleep(sleep_time)

        self.shutdown_safely()


# ---------------------------------------------------------------------------
# CLI Entrypoint
# ---------------------------------------------------------------------------

def build_arg_parser() -> argparse.ArgumentParser:
    default_data_dir = resolve_default_data_dir()
    parser = argparse.ArgumentParser(
        description="Production OCR screen-reading logger + XGBoost/CNN-BiLSTM dataset builder."
    )
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=default_data_dir,
        help=f"Directory for profiles.json, Excel log, and ML datasets (default: {default_data_dir}).",
    )
    parser.add_argument(
        "--profile",
        choices=["collapsed", "expanded"],
        default="collapsed",
        help="Layout profile matching current Results panel state (default: collapsed).",
    )
    parser.add_argument(
        "--calibrate",
        action="store_true",
        help="Interactive ROI calibration mode using cv2.selectROI; saves boxes to profiles.json.",
    )
    parser.add_argument(
        "--export-datasets",
        action="store_true",
        help="Build XGBoost (CSV) and CNN-BiLSTM (NPZ) datasets from crash_logger.xlsx and exit.",
    )
    parser.add_argument(
        "--seq-len",
        type=int,
        default=14,
        help="Sequence window length for CNN-BiLSTM tensors (default: 14).",
    )
    parser.add_argument(
        "--debug-rois",
        action="store_true",
        help="Save raw and preprocessed ROI crops into data/debug_rois/ to inspect OCR accuracy.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional override path for profiles.json (default: <data-dir>/profiles.json).",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Optional override path for Excel file (default: <data-dir>/crash_logger.xlsx).",
    )
    device_group = parser.add_mutually_exclusive_group()
    device_group.add_argument("--gpu", action="store_true", help="Force GPU for EasyOCR.")
    device_group.add_argument("--cpu", action="store_true", help="Force CPU for EasyOCR.")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    colorama_init(autoreset=True)
    args = build_arg_parser().parse_args(argv)

    data_dir: Path = args.data_dir
    data_dir.mkdir(parents=True, exist_ok=True)
    config_path: Path = args.config or (data_dir / "profiles.json")
    excel_path: Path = args.output or (data_dir / "crash_logger.xlsx")

    if args.export_datasets:
        summary = export_ml_datasets(excel_path, data_dir, seq_len=args.seq_len)
        print(json.dumps(summary, indent=2))
        return 0

    if args.calibrate:
        run_calibration(config_path, args.profile)
        return 0

    cfg = load_or_create_config(config_path)
    cfg["validation"]["ml_seq_len"] = args.seq_len
    gpu_override: Optional[bool] = True if args.gpu else (False if args.cpu else None)
    logger = CrashScreenLogger(
        cfg=cfg,
        profile_name=args.profile,
        excel_path=excel_path,
        data_dir=data_dir,
        gpu_override=gpu_override,
        debug_rois=args.debug_rois,
    )

    atexit.register(logger.shutdown_safely)

    def _handle_signal(_sig: int, _frame: Any) -> None:
        logger.stop()

    for sig_name in ("SIGINT", "SIGTERM", "SIGBREAK"):
        sig_obj = getattr(signal, sig_name, None)
        if sig_obj is not None:
            try:
                signal.signal(sig_obj, _handle_signal)
            except (ValueError, OSError):
                pass

    try:
        logger.run()
    except KeyboardInterrupt:
        logger.shutdown_safely()
    finally:
        logger.shutdown_safely()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())