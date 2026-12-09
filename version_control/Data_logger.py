"""
Live OCR monitor + CSV logger
-----------------------------
Shows a live dashboard so you can SEE that detection is correct:
  * your screen area with a box around each region (green / yellow / red)
  * every check with a status dot, the detected value and details
  * the detected results list, each with a colour-consistency marker
  * the last rows written to the CSV

Install:
    pip install easyocr mss opencv-python numpy

Run:
    python crash_monitor.py --calibrate                 (optional: draw the boxes yourself)
    python crash_monitor.py                              (expanded Results panel, like your 2nd screenshot)
    python crash_monitor.py --layout collapsed           (small results strip + bettors count visible)
    python crash_monitor.py --no-gui                     (log only, no window)

Keys in the window:  q = quit,  s = save a snapshot into ./debug
"""

import argparse
import csv
import difflib
import json
import os
import re
import threading
import time
from collections import deque
from datetime import datetime

import cv2
import easyocr
import mss
import numpy as np

CSV_FILE = "game_log.csv"
CSV_HEADER = ["timestamp", "multiplier", "bettors", "results", "status"]
PAD = 10  # border added around crops before OCR

# ----------------------------------------------------------------------------
# Screen regions (pixels on the full screen, assuming the browser sits at the
# right side of a 1917x1078 screen like in your screenshots).
# If the boxes are off, run --calibrate.
# ----------------------------------------------------------------------------
LAYOUTS = {
    # Results panel opened: full history grid + the "Results" label.
    # (The game hides the bettors counter in this view.)
    "expanded": {
        "multiplier":    {"left": 1367, "top": 330, "width": 360, "height": 110},
        "results":       {"left": 1200, "top": 465, "width": 690, "height": 165},
        "results_label": {"left": 1210, "top": 640, "width": 100, "height": 34},
    },
    # Results panel closed: one-line strip + the bettors counter on the graph.
    "collapsed": {
        "multiplier": {"left": 1365, "top": 330, "width": 365, "height": 110},
        "results":    {"left": 1215, "top": 640, "width": 590, "height": 36},
        "bettors":    {"left": 1795, "top": 548, "width": 90,  "height": 42},
    },
}

# Colour of the result chips vs value (inferred from your screenshots).
# Edit if the game uses other bands.  (upper_limit, colour)
COLOR_BANDS = [(2.0, "amber"), (5.0, "red"), (10.0, "blue"), (float("inf"), "green")]

MULT_RE = re.compile(r"\d+\.\d{2}x")

OK, WARN, FAIL, NA = "ok", "warn", "fail", "na"
ORDER = {FAIL: 3, WARN: 2, OK: 1, NA: 0}
COL = {OK: (80, 200, 80), WARN: (0, 200, 255), FAIL: (70, 70, 235), NA: (140, 140, 140)}
CHIP_DRAW = {"amber": (0, 170, 255), "red": (60, 90, 245), "blue": (255, 170, 50),
             "green": (80, 205, 80), None: (210, 210, 210)}


# ----------------------------------------------------------------------------
# Regions
# ----------------------------------------------------------------------------
def region_file(layout):
    return f"regions_{layout}.json"


def load_regions(layout):
    regions = {k: dict(v) for k, v in LAYOUTS[layout].items()}
    path = region_file(layout)
    if os.path.exists(path):
        with open(path) as f:
            regions.update(json.load(f))
    return regions


def union_box(regions, margin=15):
    left = max(0, min(r["left"] for r in regions.values()) - margin)
    top = max(0, min(r["top"] for r in regions.values()) - margin)
    right = max(r["left"] + r["width"] for r in regions.values()) + margin
    bottom = max(r["top"] + r["height"] for r in regions.values()) + margin
    return {"left": left, "top": top, "width": right - left, "height": bottom - top}


def calibrate(layout):
    with mss.mss() as sct:
        mon = sct.monitors[1]
        full = np.array(sct.grab(mon))[:, :, :3]
    out = {}
    for name in LAYOUTS[layout]:
        print(f"Draw a box around '{name}' and press ENTER.")
        x, y, w, h = cv2.selectROI(f"Select {name}", np.ascontiguousarray(full))
        cv2.destroyAllWindows()
        out[name] = {"left": int(x + mon["left"]), "top": int(y + mon["top"]),
                     "width": int(w), "height": int(h)}
    with open(region_file(layout), "w") as f:
        json.dump(out, f, indent=2)
    print("Saved", region_file(layout))


# ----------------------------------------------------------------------------
# OCR helpers
# ----------------------------------------------------------------------------
def preprocess(img, scale):
    v = img.max(axis=2)  # brightest channel: coloured text on dark bg
    v = cv2.resize(v, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    return cv2.copyMakeBorder(v, PAD, PAD, PAD, PAD, cv2.BORDER_CONSTANT, value=0)


def normalise_mult(text):
    t = text.lower().replace(",", ".").replace(" ", "").replace("*", "x")
    t = re.sub(r"[^0-9.x]", "", t)
    num = t.replace("x", "")
    if "." not in num and len(num) >= 3:  # game always shows 2 decimals
        num = num[:-2] + "." + num[-2:]
    try:
        float(num)
    except ValueError:
        return ""
    return num + "x"


def read_multiplier(reader, img):
    raw = reader.readtext(preprocess(img, 2), allowlist="0123456789.xX", detail=1)
    if not raw:
        return "", 0.0
    raw.sort(key=lambda r: r[0][0][0])
    text = "".join(r[1] for r in raw)
    return normalise_mult(text), float(np.mean([r[2] for r in raw]))


def read_bettors(reader, img):
    raw = reader.readtext(preprocess(img, 4), allowlist="0123456789", detail=1)
    if not raw:
        return "", 0.0
    raw.sort(key=lambda r: r[0][0][0])
    text = "".join(r[1] for r in raw)
    return (text if text.isdigit() else ""), float(np.mean([r[2] for r in raw]))


def read_label(reader, img):
    raw = reader.readtext(preprocess(img, 3), allowlist="RESULTSresults", detail=1)
    text = "".join(r[1] for r in sorted(raw, key=lambda r: r[0][0][0])).lower()
    return text, difflib.SequenceMatcher(None, text, "results").ratio()


def chip_color(crop):
    if crop.size == 0:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    mask = (hsv[..., 2] > 150) & (hsv[..., 1] > 100)
    if mask.sum() < 15:
        return None
    h = int(np.median(hsv[..., 0][mask]))
    if 95 <= h <= 135:
        return "blue"
    if 36 <= h < 95:
        return "green"
    if h <= 13 or h >= 165:
        return "red"
    return "amber"


def expected_color(v):
    for limit, name in COLOR_BANDS:
        if v < limit:
            return name


def near_boundary(v):
    return any(abs(v - b) / b < 0.15 for b, _ in COLOR_BANDS[:-1])


def read_results(reader, img, scale=3):
    """Returns (items in reading order, rejected texts).
    item = {val, num, conf, seen, exp}"""
    raw = reader.readtext(preprocess(img, scale), allowlist="0123456789.xX", detail=1)
    items, rejected = [], []
    H, W = img.shape[:2]
    for box, txt, conf in raw:
        xs = [p[0] for p in box]
        ys = [p[1] for p in box]
        x0, x1 = (min(xs) - PAD) / scale, (max(xs) - PAD) / scale
        y0, y1 = (min(ys) - PAD) / scale, (max(ys) - PAD) / scale
        t = txt.lower().replace(",", ".").replace(" ", "")
        toks = re.findall(r"\d+\.\d{2}x", t)
        if not toks:
            fixed = normalise_mult(txt)
            if MULT_RE.fullmatch(fixed) and len(re.sub(r"\D", "", txt)) >= 3:
                toks = [fixed]
            else:
                rejected.append(txt)
                continue
        n = len(toks)
        for i, tok in enumerate(toks):
            sx0 = x0 + (x1 - x0) * i / n
            sx1 = x0 + (x1 - x0) * (i + 1) / n
            crop = img[max(0, int(y0)):min(H, int(y1) + 1), max(0, int(sx0)):min(W, int(sx1) + 1)]
            num = float(tok[:-1])
            items.append({"val": tok, "num": num, "conf": float(conf),
                          "seen": chip_color(crop), "exp": expected_color(num),
                          "cx": (sx0 + sx1) / 2, "cy": (y0 + y1) / 2, "h": y1 - y0})
    if not items:
        return [], rejected
    # reading order: group into rows, then left -> right
    tol = max(4.0, 0.6 * float(np.median([i["h"] for i in items])))
    items.sort(key=lambda i: i["cy"])
    rows, cur = [], [items[0]]
    for it in items[1:]:
        if it["cy"] - cur[0]["cy"] > tol:
            rows.append(cur)
            cur = [it]
        else:
            cur.append(it)
    rows.append(cur)
    ordered = [i for r in rows for i in sorted(r, key=lambda i: i["cx"])]
    return ordered, rejected


# ----------------------------------------------------------------------------
# Background worker for the (slower) results OCR so the multiplier stays live
# ----------------------------------------------------------------------------
class ResultsWorker(threading.Thread):
    def __init__(self, reader):
        super().__init__(daemon=True)
        self.reader = reader
        self.lock = threading.Lock()
        self.crops = None
        self.out = {"items": [], "rejected": [], "label": None, "stamp": 0.0}
        self.running = True

    def feed(self, results_crop, label_crop):
        with self.lock:
            self.crops = (results_crop.copy(), None if label_crop is None else label_crop.copy())

    def run(self):
        while self.running:
            with self.lock:
                crops = self.crops
                self.crops = None
            if crops is None:
                time.sleep(0.05)
                continue
            items, rejected = read_results(self.reader, crops[0])
            label = read_label(self.reader, crops[1]) if crops[1] is not None else None
            with self.lock:
                self.out = {"items": items, "rejected": rejected, "label": label,
                            "stamp": time.time()}

    def get(self):
        with self.lock:
            return self.out


# ----------------------------------------------------------------------------
# Checks
# ----------------------------------------------------------------------------
def chk(name, status, value, detail, region):
    return {"name": name, "status": status, "value": value, "detail": detail, "region": region}


def build_checks(args, regions, mult, bet, res):
    checks = []

    # --- multiplier ---------------------------------------------------------
    mt, mconf = mult
    if not mt:
        checks.append(chk("Multiplier: read", FAIL, "-", "nothing / unreadable text", "multiplier"))
    else:
        v = float(mt[:-1])
        checks.append(chk("Multiplier: read", OK if mconf >= 0.5 else WARN, mt,
                          f"OCR confidence {mconf:.2f}", "multiplier"))
        ok = args.min_mult <= v <= args.max_mult
        checks.append(chk("Multiplier: range", OK if ok else FAIL, f"{v:,.2f}",
                          f"allowed {args.min_mult} - {args.max_mult:,.0f}", "multiplier"))

    # --- bettors ------------------------------------------------------------
    if "bettors" in regions:
        bt, bconf = bet
        if not bt:
            checks.append(chk("Bettors: read", NA, "-", "no number visible (panel covering it?)", "bettors"))
        else:
            n = int(bt)
            ok = 0 <= n <= args.max_bettors
            st = FAIL if not ok else (OK if bconf >= 0.5 else WARN)
            checks.append(chk("Bettors: read", st, str(n),
                              f"confidence {bconf:.2f}, allowed 0-{args.max_bettors}", "bettors"))

    # --- results ------------------------------------------------------------
    items, rejected, label = res["items"], res["rejected"], res["label"]
    if res["stamp"] == 0:
        checks.append(chk("Results: read", NA, "-", "waiting for first OCR pass...", "results"))
        return checks
    if not items:
        checks.append(chk("Results: read", FAIL, "0 values", "no result chips found", "results"))
    else:
        low = [i for i in items if i["conf"] < 0.4]
        bad = [i for i in items if i["num"] < 1.0]
        st = FAIL if bad else (WARN if (low or rejected) else OK)
        extra = []
        if low:
            extra.append(f"{len(low)} low-conf")
        if rejected:
            extra.append(f"{len(rejected)} unreadable")
        if bad:
            extra.append(f"{len(bad)} below 1.00x")
        checks.append(chk("Results: read", st, f"{len(items)} values",
                          ", ".join(extra) or "all parsed, all >= 1.00x", "results"))
        mism = [i for i in items
                if i["seen"] and i["seen"] != i["exp"] and not near_boundary(i["num"])]
        seen_any = any(i["seen"] for i in items)
        if not seen_any:
            checks.append(chk("Results: colour match", NA, "-", "colour not measurable", "results"))
        else:
            checks.append(chk("Results: colour match", WARN if mism else OK,
                              f"{len(mism)} mismatch" if mism else "all match",
                              ", ".join(i["val"] for i in mism[:4]) or "chip colour fits value range",
                              "results"))
    if label is not None:
        text, ratio = label
        st = OK if ratio >= 0.8 else (WARN if ratio >= 0.6 else FAIL)
        checks.append(chk("Label: 'Results' panel", st, text or "-", f"match {ratio:.2f}", "results_label"))
    return checks


def overall(checks):
    return max((c["status"] for c in checks), key=ORDER.get, default=NA)


# ----------------------------------------------------------------------------
# Dashboard
# ----------------------------------------------------------------------------
W, H = 1240, 720


def put(img, text, org, scale=0.55, color=(230, 230, 230), thick=1):
    cv2.putText(img, str(text), org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def dashboard(frame, union, regions, checks, items, recent, fps):
    canvas = np.full((H, W, 3), 28, np.uint8)
    st = overall(checks)
    msg = {OK: "ALL GREEN - numbers detected correctly",
           WARN: "WARNING - check the yellow rows",
           FAIL: "PROBLEM - check the red rows",
           NA: "waiting for data..."}[st]
    cv2.rectangle(canvas, (0, 0), (W, 50), COL[st], -1)
    put(canvas, msg, (15, 34), 0.9, (20, 20, 20), 2)
    put(canvas, f"{fps:.1f} fps", (W - 110, 32), 0.6, (20, 20, 20), 2)

    # live preview with region boxes
    prev = frame.copy()
    for name, r in regions.items():
        rs = max([c["status"] for c in checks if c["region"] == name], key=ORDER.get, default=NA)
        x, y = r["left"] - union["left"], r["top"] - union["top"]
        cv2.rectangle(prev, (x, y), (x + r["width"], y + r["height"]), COL[rs], 3)
        put(prev, name, (x, max(18, y - 6)), 0.8, COL[rs], 2)
    ph = int(frame.shape[0] * 640 / frame.shape[1])
    canvas[62:62 + ph, 10:650] = cv2.resize(prev, (640, ph))

    # recent CSV rows
    y = 62 + ph + 28
    put(canvas, "Last rows written to game_log.csv", (10, y), 0.55, (160, 200, 255))
    for line in list(recent)[-14:]:
        y += 21
        put(canvas, line[:88], (10, y), 0.42, (200, 200, 200))

    # checks table
    x0, y = 675, 82
    put(canvas, "Checks", (x0, 68), 0.65, (160, 200, 255), 1)
    for c in checks:
        cv2.circle(canvas, (x0 + 10, y - 5), 8, COL[c["status"]], -1)
        put(canvas, c["name"], (x0 + 28, y), 0.55)
        put(canvas, str(c["value"])[:18], (x0 + 300, y), 0.6, COL[c["status"]], 2)
        put(canvas, str(c["detail"])[:62], (x0 + 28, y + 18), 0.42, (150, 150, 150))
        y += 42

    # detected results with colour marker
    y = max(y + 15, 470)
    put(canvas, "Detected results (reading order)  - dot = chip colour fits value", (x0, y), 0.55, (160, 200, 255))
    y += 28
    x = x0
    for it in items[:40]:
        if x + 85 > W - 10:
            x, y = x0, y + 28
        match = (it["seen"] is None) or (it["seen"] == it["exp"]) or near_boundary(it["num"])
        cv2.circle(canvas, (x + 5, y - 5), 4, COL[OK] if match else COL[WARN], -1)
        put(canvas, it["val"], (x + 14, y), 0.5, CHIP_DRAW[it["seen"]], 1)
        x += 90
    put(canvas, "q = quit   s = save snapshot", (x0, H - 12), 0.45, (130, 130, 130))
    return canvas


# ----------------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------------
def prepare_csv():
    if os.path.exists(CSV_FILE):
        with open(CSV_FILE, newline="", encoding="utf-8") as f:
            first = f.readline().strip()
        if first != ",".join(CSV_HEADER):
            os.rename(CSV_FILE, f"game_log_old_{int(time.time())}.csv")
    new = not os.path.exists(CSV_FILE)
    f = open(CSV_FILE, "a", newline="", encoding="utf-8")
    w = csv.writer(f)
    if new:
        w.writerow(CSV_HEADER)
        f.flush()
    return f, w


def run(args):
    regions = load_regions(args.layout)
    union = union_box(regions)
    print("Loading EasyOCR models (first run downloads them)...")
    reader_fast = easyocr.Reader(["en"], gpu=True)
    reader_slow = easyocr.Reader(["en"], gpu=True)
    worker = ResultsWorker(reader_slow)
    worker.start()

    f, writer = prepare_csv()
    recent = deque(maxlen=14)
    last_key, last_t, fps = None, time.time(), 0.0
    os.makedirs("debug", exist_ok=True)

    with mss.mss() as sct:
        try:
            while True:
                frame = np.ascontiguousarray(np.array(sct.grab(union))[:, :, :3])
                crops = {}
                for n, r in regions.items():
                    y, x = r["top"] - union["top"], r["left"] - union["left"]
                    crops[n] = frame[y:y + r["height"], x:x + r["width"]]

                mult = read_multiplier(reader_fast, crops["multiplier"])
                bet = read_bettors(reader_fast, crops["bettors"]) if "bettors" in crops else ("", 0.0)
                worker.feed(crops["results"], crops.get("results_label"))
                res = worker.get()

                checks = build_checks(args, regions, mult, bet, res)
                st = overall(checks)

                results_str = " | ".join(i["val"] for i in res["items"])
                key = (mult[0], bet[0], results_str)
                if key != last_key and mult[0]:
                    ts = datetime.now().isoformat(timespec="milliseconds")
                    row = [ts, mult[0], bet[0], results_str, st.upper()]
                    writer.writerow(row)
                    f.flush()
                    recent.append(f"{ts[11:]}  {mult[0]:>10}  {bet[0] or '-':>4}  {st.upper():<4}  {results_str}")
                    last_key = key

                now = time.time()
                fps = 0.9 * fps + 0.1 / max(1e-3, now - last_t)
                last_t = now

                if args.no_gui:
                    print(f"{mult[0]:>10} bettors={bet[0] or '-'} status={st} results={len(res['items'])}")
                    time.sleep(args.interval)
                    continue

                img = dashboard(frame, union, regions, checks, res["items"], recent, fps)
                cv2.imshow("Live OCR monitor", img)
                k = cv2.waitKey(int(args.interval * 1000)) & 0xFF
                if k == ord("q"):
                    break
                if k == ord("s"):
                    stamp = datetime.now().strftime("%H%M%S")
                    cv2.imwrite(f"debug/dashboard_{stamp}.png", img)
                    for n, c in crops.items():
                        cv2.imwrite(f"debug/{stamp}_{n}.png", c)
                    print("snapshot saved to ./debug")
        except KeyboardInterrupt:
            pass
        finally:
            worker.running = False
            f.close()
            cv2.destroyAllWindows()
            print("Stopped. Data in", CSV_FILE)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", choices=LAYOUTS.keys(), default="expanded")
    ap.add_argument("--calibrate", action="store_true")
    ap.add_argument("--no-gui", action="store_true")
    ap.add_argument("--interval", type=float, default=0.05, help="extra delay per loop (s)")
    ap.add_argument("--min-mult", type=float, default=1.00)
    ap.add_argument("--max-mult", type=float, default=100000.0)
    ap.add_argument("--max-bettors", type=int, default=100000)
    a = ap.parse_args()
    calibrate(a.layout) if a.calibrate else run(a)