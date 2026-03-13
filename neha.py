#!/usr/bin/env python3
"""
Vehicle Detection + Indian License Plate Recognition
Using two asnn NBG models:
  - yolov8n.nb  + libnn_yolov8n.so  → Vehicle detection (80-class COCO)
  - plate.nb    + plate.so          → License plate detection (1-class)

Pipeline:
  Source → YOLOv8n NBG (vehicles) → Plate NBG (per vehicle ROI) → OCR → Indian Format → Save

Supported sources  (--type):
  usb    --device 0
  rtsp   --device rtsp://192.168.1.1/stream
  mipi   --device 0
  video  --input  /path/to/input.mp4  [--output /path/to/output.mp4]

Usage – live camera:
    python vehicle_plate_recognition.py \
        --vehicle-model yolov8n.nb  --vehicle-library libnn_yolov8n.so \
        --plate-model   plate.nb    --plate-library   plate.so \
        --type usb --device 0

Usage – MP4 file:
    python vehicle_plate_recognition.py \
        --vehicle-model yolov8n.nb  --vehicle-library libnn_yolov8n.so \
        --plate-model   plate.nb    --plate-library   plate.so \
        --type video \
        --input  traffic.mp4 \
        --output traffic_annotated.mp4
"""

import numpy as np
import os, sys, re, time, threading, queue, json, argparse
from datetime import datetime
from pathlib import Path

import cv2 as cv

from asnn.api import asnn
from asnn.types import *

os.environ["QT_QPA_PLATFORM"] = "xcb"

# ══════════════════════════════════════════════════════════════════════════════
#  MODEL CONSTANTS
# ══════════════════════════════════════════════════════════════════════════════

# ── YOLOv8n (vehicle, 80-class COCO) ─────────────────────────────────────────
V8_GRID0,  V8_GRID1,  V8_GRID2  = 20, 40, 80   # 640/32, 640/16, 640/8
V8_LISTSIZE = 144                                # 80 classes + 4x16 DFL
V8_SPAN     = 1
V8_NUM_CLS  = 80
V8_OBJ_THRESH = 0.45
V8_NMS_THRESH = 0.45

# ── Plate model (1-class) ─────────────────────────────────────────────────────
PL_GRID0,  PL_GRID1,  PL_GRID2  = 20, 40, 80
PL_LISTSIZE = 65                                 # 1 class + 4x16 DFL
PL_SPAN     = 1
PL_NUM_CLS  = 1
PL_OBJ_THRESH = 0.35
PL_NMS_THRESH = 0.45

# ── Shared ────────────────────────────────────────────────────────────────────
INPUT_SIZE  = 640
mean        = np.array([0.0, 0.0, 0.0], dtype=np.float32)
var         = 255.0

DFL_MATRIX  = np.arange(16, dtype=np.float32).reshape(16, 1)   # (16,1)

# COCO vehicle class IDs
VEHICLE_CLASSES = {
    1: "Bicycle",
    2: "Car",
    3: "Motorcycle",
    5: "Bus",
    7: "Truck",
}

# ══════════════════════════════════════════════════════════════════════════════
#  INDIAN NUMBER PLATE PATTERNS
# ══════════════════════════════════════════════════════════════════════════════

INDIAN_PLATE_PATTERNS = [
    # Standard: MH12AB1234  (state 2, district 2, series 1-3, num 1-4)
    (r'^[A-Z]{2}\d{2}[A-Z]{1,3}\d{1,4}$',   "Standard"),
    # BH Series: 22BH1234AA
    (r'^\d{2}BH\d{4}[A-Z]{2}$',              "BH-Series"),
    # EV: MH12EA1234
    (r'^[A-Z]{2}\d{2}E[A-Z]\d{1,4}$',        "EV"),
]

INDIAN_STATE_CODES = {
    "AN","AP","AR","AS","BR","CH","CG","DD","DL","DN","GA","GJ",
    "HP","HR","JH","JK","KA","KL","LA","LD","MH","ML","MN","MP",
    "MZ","NL","OD","PB","PY","RJ","SK","TN","TR","TS","UK","UP","WB",
}

OUTPUT_DIR = Path("plate_captures")
OUTPUT_DIR.mkdir(exist_ok=True)
LOG_FILE   = OUTPUT_DIR / "detections.json"
detections_log: list = []

# ══════════════════════════════════════════════════════════════════════════════
#  VOTE BUFFER  — stabilise noisy OCR across frames
# ══════════════════════════════════════════════════════════════════════════════

from collections import Counter, defaultdict

class PlateVoteBuffer:
    """
    Tracks OCR readings for each detected plate region across multiple frames.

    Strategy:
      - Each plate box (tracked by approximate pixel position) accumulates
        OCR votes in a Counter.
      - A reading is accepted when ONE candidate has ≥ VOTE_WIN votes AND
        represents ≥ VOTE_RATIO of all votes cast for that region.
      - Accepted readings are cleared so the next appearance starts fresh.
      - Stale trackers (no update for STALE_FRAMES) are pruned automatically.

    This eliminates saving every noisy single-frame OCR variant.
    """
    VOTE_WIN    = 3      # minimum votes for a winner
    VOTE_RATIO  = 0.50   # winner must hold ≥ 50 % of votes
    STALE_FRAMES = 15    # prune tracker if unseen for this many frames
    IOU_MATCH   = 0.35   # IoU threshold to re-identify same box across frames

    def __init__(self):
        # tracker_id → {"box": (x1,y1,x2,y2), "votes": Counter,
        #                "last_frame": int, "accepted": bool}
        self._trackers: dict = {}
        self._next_id = 0

    @staticmethod
    def _iou(a, b):
        ax1,ay1,ax2,ay2 = a
        bx1,by1,bx2,by2 = b
        ix1 = max(ax1,bx1); iy1 = max(ay1,by1)
        ix2 = min(ax2,bx2); iy2 = min(ay2,by2)
        iw  = max(0, ix2-ix1); ih = max(0, iy2-iy1)
        inter = iw*ih
        if inter == 0: return 0.0
        ua = (ax2-ax1)*(ay2-ay1) + (bx2-bx1)*(by2-by1) - inter
        return inter / max(ua, 1)

    def _find_tracker(self, box):
        best_id, best_iou = None, 0.0
        for tid, tr in self._trackers.items():
            iou = self._iou(box, tr["box"])
            if iou > best_iou:
                best_iou, best_id = iou, tid
        if best_iou >= self.IOU_MATCH:
            return best_id
        return None

    def add_vote(self, box, text: str, frame_no: int):
        """Feed one OCR reading for a plate box. Returns winner text or None."""
        tid = self._find_tracker(box)
        if tid is None:
            tid = self._next_id
            self._next_id += 1
            self._trackers[tid] = {
                "box": box, "votes": Counter(),
                "last_frame": frame_no, "accepted": False
            }
        tr = self._trackers[tid]
        tr["box"]        = box        # update position
        tr["last_frame"] = frame_no

        if tr["accepted"]:
            return None               # already accepted, ignore until stale

        if text:
            tr["votes"][text] += 1

        total = sum(tr["votes"].values())
        if total == 0:
            return None

        winner, win_count = tr["votes"].most_common(1)[0]
        if win_count >= self.VOTE_WIN and win_count / total >= self.VOTE_RATIO:
            tr["accepted"] = True
            return winner

        return None

    def prune(self, current_frame: int):
        """Remove stale trackers that haven't been updated recently."""
        stale = [tid for tid, tr in self._trackers.items()
                 if current_frame - tr["last_frame"] > self.STALE_FRAMES]
        for tid in stale:
            del self._trackers[tid]

    def reset_accepted(self, box, frame_no: int):
        """Call after cooldown expires so the same plate can be re-accepted."""
        tid = self._find_tracker(box)
        if tid and self._trackers[tid]["accepted"]:
            self._trackers[tid]["votes"].clear()
            self._trackers[tid]["accepted"] = False

# ══════════════════════════════════════════════════════════════════════════════
#  YOLOv8 DFL POST-PROCESS
# ══════════════════════════════════════════════════════════════════════════════

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def softmax(x, axis=-1):
    e = np.exp(x - x.max(axis=axis, keepdims=True))
    return e / e.sum(axis=axis, keepdims=True)

def decode_outputs(raw_list, listsize, num_cls, grids, obj_thresh):
    """
    Decode 3 raw output tensors from YOLOv8 DFL head.
    raw_list: [small_feat, medium_feat, large_feat]  (each flat float32)
    grids   : (g0, g1, g2)  e.g. (20, 40, 80)
    Returns: boxes(N,4) xyxy norm, scores(N,), cls_ids(N,)
    """
    all_boxes, all_scores, all_cls = [], [], []

    for raw, g in zip(raw_list, grids):
        # reshape → (g, g, span, listsize)
        feat = raw.reshape(V8_SPAN, listsize, g, g)
        feat = np.transpose(feat, (2, 3, 0, 1))  # (g,g,span,L)

        cls_logits = feat[..., :num_cls]           # (g,g,span,C)
        dfl_raw    = feat[..., num_cls:]           # (g,g,span,4*16)

        cls_probs  = sigmoid(cls_logits)
        scores     = cls_probs.max(axis=-1)        # (g,g,span)
        cls_ids    = cls_probs.argmax(axis=-1)     # (g,g,span)

        # DFL decode for each of 4 edges
        dfl_raw    = dfl_raw.reshape(*feat.shape[:3], 4, 16)  # (g,g,sp,4,16)
        dfl_soft   = softmax(dfl_raw, axis=-1)                # (g,g,sp,4,16)
        ltrb       = (dfl_soft @ DFL_MATRIX)[..., 0]          # (g,g,sp,4)

        # Build meshgrid
        xs = np.arange(g, dtype=np.float32)
        ys = np.arange(g, dtype=np.float32)
        gx, gy = np.meshgrid(xs, ys)              # (g,g)
        gx = gx[:, :, np.newaxis]                 # (g,g,1)
        gy = gy[:, :, np.newaxis]

        # cx/cy in grid units, ltrb in grid units
        cx = gx + 0.5
        cy = gy + 0.5

        x1 = (cx - ltrb[..., 0]) / g
        y1 = (cy - ltrb[..., 1]) / g
        x2 = (cx + ltrb[..., 2]) / g
        y2 = (cy + ltrb[..., 3]) / g

        boxes = np.stack([x1, y1, x2, y2], axis=-1)  # (g,g,sp,4)

        # Flatten & threshold
        boxes   = boxes.reshape(-1, 4)
        scores  = scores.flatten()
        cls_ids = cls_ids.flatten()

        mask = scores >= obj_thresh
        if mask.any():
            all_boxes.append(boxes[mask])
            all_scores.append(scores[mask])
            all_cls.append(cls_ids[mask])

    if not all_boxes:
        return None, None, None

    return (np.concatenate(all_boxes),
            np.concatenate(all_scores),
            np.concatenate(all_cls))

def nms_per_class(boxes, scores, cls_ids, iou_thresh):
    """Per-class NMS. Returns filtered (boxes, scores, cls_ids)."""
    out_b, out_s, out_c = [], [], []
    for c in np.unique(cls_ids):
        m    = cls_ids == c
        keep = _nms(boxes[m], scores[m], iou_thresh)
        out_b.append(boxes[m][keep])
        out_s.append(scores[m][keep])
        out_c.append(cls_ids[m][keep])
    if not out_b:
        return None, None, None
    return np.concatenate(out_b), np.concatenate(out_s), np.concatenate(out_c)

def _nms(boxes, scores, iou_thresh):
    x1,y1,x2,y2 = boxes[:,0],boxes[:,1],boxes[:,2],boxes[:,3]
    areas = (x2-x1)*(y2-y1)
    order = scores.argsort()[::-1]
    keep  = []
    while order.size:
        i = order[0]; keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        w   = np.maximum(0.0, xx2-xx1)
        h   = np.maximum(0.0, yy2-yy1)
        iou = (w*h)/(areas[i]+areas[order[1:]]-w*h+1e-6)
        order = order[np.where(iou<=iou_thresh)[0]+1]
    return np.array(keep, dtype=int)

# ══════════════════════════════════════════════════════════════════════════════
#  IMAGE PREPROCESS
# ══════════════════════════════════════════════════════════════════════════════

def preprocess(img: np.ndarray) -> np.ndarray:
    """BGR uint8 → float32 CHW, normalised 0-1, shape (3,640,640)"""
    r = cv.resize(img, (INPUT_SIZE, INPUT_SIZE)).astype(np.float32)
    r = (r - mean) / var
    return r.transpose(2, 0, 1)   # CHW

# ══════════════════════════════════════════════════════════════════════════════
#  INDIAN PLATE VALIDATION
# ══════════════════════════════════════════════════════════════════════════════

def normalize_plate(raw: str) -> str:
    t = raw.upper().strip()
    t = re.sub(r'[^A-Z0-9]', '', t)
    return t

def _fix_leading_zero(text: str) -> str:
    """
    OCR often drops the leading zero from 2-digit district codes.
    e.g. DL3CAF0001 → DL03CAF0001,  UK7CB4836 → UK07CB4836
    Heuristic: if chars 2-3 are digit+letter, insert a zero after state code.
    """
    if len(text) >= 8 and text[0:2].isalpha() and text[2].isdigit() and text[3].isalpha():
        return text[:2] + '0' + text[2:]
    return text

def validate_indian_plate(text: str):
    """
    Returns (text, plate_type, state, confidence) only for strict pattern matches.
    Applies leading-zero correction for missing district zero before matching.
    """
    text = normalize_plate(text)
    if len(text) < 7:
        return None

    # Try original first, then with leading-zero correction
    candidates = [text, _fix_leading_zero(text)]
    # deduplicate while preserving order
    seen = set()
    candidates = [c for c in candidates if not (c in seen or seen.add(c))]

    for candidate in candidates:
        for pattern, ptype in INDIAN_PLATE_PATTERNS:
            if re.match(pattern, candidate):
                state = candidate[:2] if ptype != "BH-Series" else "BH"
                conf  = "HIGH" if state in INDIAN_STATE_CODES else "MEDIUM"
                return candidate, ptype, state, conf

    return None

def fmt_plate(text: str, ptype: str) -> str:
    """
    Format plate for display using regex groups — works for any series length.
      Standard / EV:  UK07CB4836  → UK-07-CB-4836
                      MH12ABC1234 → MH-12-ABC-1234
                      UK07C4836   → UK-07-C-4836
      BH-Series:      22BH1234AA  → 22-BH-1234-AA
      Others:         returned unchanged
    """
    if ptype in ("Standard", "EV"):
        m = re.match(r'^([A-Z]{2})(\d{2})([A-Z]{1,3})(\d{1,4})$', text)
        if m:
            return "-".join(m.groups())
    elif ptype == "BH-Series":
        m = re.match(r'^(\d{2})(BH)(\d{4})([A-Z]{2})$', text)
        if m:
            return "-".join(m.groups())
    return text

# ══════════════════════════════════════════════════════════════════════════════
#  OCR ENGINE  — priority cascade
#
#  Rank  Engine            Why
#  ────  ──────────────    ────────────────────────────────────────────────────
#  1     fast-plate-ocr    Plate-specific ONNX model, ~95 % plate accuracy,
#                          very fast on CPU (no GPU needed)
#                          pip install fast-plate-ocr onnxruntime
#
#  2     PaddleOCR         Strong CRNN-based OCR, good on short strings,
#                          well-tested on Asian + Latin plates
#                          pip install paddlepaddle paddleocr
#
#  3     Tesseract 4 LSTM  Classic fallback, lightweight, good with whitelist
#                          sudo apt install tesseract-ocr
#                          pip install pytesseract
#
#  4     EasyOCR           General-purpose deep OCR — last resort only
#                          pip install easyocr
#
#  The first engine that initialises successfully is used.
#  Override with --ocr-engine fast|paddle|tesseract|easyocr
# ══════════════════════════════════════════════════════════════════════════════

# Indian plate character set (no lowercase, no punctuation)
_PLATE_CHARS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'

def _enhance_plate(img: np.ndarray) -> np.ndarray:
    """
    Shared image enhancement for all OCR engines.
    Returns a clean grayscale binary image scaled to h=64px.
    """
    if img is None or img.size == 0:
        return img
    h, w = img.shape[:2]
    # 1. Scale to fixed height 64 px preserving aspect ratio
    scale  = 64 / max(h, 1)
    new_w  = max(int(w * scale), 10)
    img    = cv.resize(img, (new_w, 64), interpolation=cv.INTER_LANCZOS4)
    # 2. Grayscale
    gray   = cv.cvtColor(img, cv.COLOR_BGR2GRAY)
    # 3. CLAHE — local contrast equalisation
    clahe  = cv.createCLAHE(clipLimit=2.5, tileGridSize=(4, 4))
    gray   = clahe.apply(gray)
    # 4. Bilateral denoise — smooths noise but keeps character edges sharp
    gray   = cv.bilateralFilter(gray, 7, 50, 50)
    # 5. Sharpen
    kernel = np.array([[-1,-1,-1],[-1,9,-1],[-1,-1,-1]], dtype=np.float32)
    gray   = cv.filter2D(gray, -1, kernel)
    gray   = np.clip(gray, 0, 255).astype(np.uint8)
    # 6. Otsu binarise
    _, bw  = cv.threshold(gray, 0, 255, cv.THRESH_BINARY + cv.THRESH_OTSU)
    # 7. Morphological close — joins broken strokes
    k      = cv.getStructuringElement(cv.MORPH_RECT, (2, 2))
    bw     = cv.morphologyEx(bw, cv.MORPH_CLOSE, k)
    return bw

def _clean(text: str) -> str:
    """Strip everything except plate characters."""
    return re.sub(r'[^A-Z0-9]', '', text.upper())


# ── Engine 1: fast-plate-ocr (plate-specific ONNX model) ─────────────────────
class _FastPlateOCR:
    NAME = "fast-plate-ocr"

    def __init__(self):
        from fast_plate_ocr import LicensePlateRecognizer
        # cct-xs-v1-global-model covers alphanumeric plates worldwide
        self._m = LicensePlateRecognizer('cct-xs-v1-global-model')
        print(f"[OCR] ✔ {self.NAME} ready (global ONNX model)")

    def read(self, plate_img: np.ndarray) -> str:
        # fast-plate-ocr expects a BGR crop — do NOT pass binarised image
        if plate_img is None or plate_img.size == 0:
            return ""
        h, w = plate_img.shape[:2]
        # ensure minimum size for model
        if h < 32 or w < 64:
            plate_img = cv.resize(plate_img, (max(w, 64), max(h, 32)),
                                  interpolation=cv.INTER_LANCZOS4)
        results = self._m.run(plate_img)   # returns list of strings
        if results:
            return _clean(results[0])
        return ""


# ── Engine 2: PaddleOCR ───────────────────────────────────────────────────────
class _PaddleOCR:
    NAME = "PaddleOCR"

    def __init__(self):
        from paddleocr import PaddleOCR
        # use_angle_cls=True handles upside-down plates
        # rec_char_type='en' = English/numeric only → fewer misreads
        self._ocr = PaddleOCR(use_angle_cls=True,
                               lang='en',
                               use_gpu=False,
                               show_log=False)
        print(f"[OCR] ✔ {self.NAME} ready")

    def read(self, plate_img: np.ndarray) -> str:
        if plate_img is None or plate_img.size == 0:
            return ""
        # PaddleOCR works on the colour image (not binarised)
        result = self._ocr.ocr(plate_img, cls=True)
        if not result or not result[0]:
            return ""
        # Collect all recognised strings, pick highest confidence
        texts = []
        for line in result[0]:
            if line and len(line) >= 2:
                txt, conf = line[1][0], line[1][1]
                texts.append((_clean(txt), conf))
        if not texts:
            return ""
        texts.sort(key=lambda x: x[1], reverse=True)
        return texts[0][0]


# ── Engine 3: Tesseract 4 LSTM ────────────────────────────────────────────────
class _TesseractOCR:
    NAME = "Tesseract"

    # PSM modes to try in order — 7=single line, 8=single word, 13=raw line
    _PSM_MODES = [7, 8, 13]

    def __init__(self):
        import pytesseract
        self._pt = pytesseract
        # verify it works
        pytesseract.get_tesseract_version()
        print(f"[OCR] ✔ {self.NAME} v{pytesseract.get_tesseract_version()} ready")

    def read(self, plate_img: np.ndarray) -> str:
        if plate_img is None or plate_img.size == 0:
            return ""
        bw   = _enhance_plate(plate_img)
        best = ""
        for psm in self._PSM_MODES:
            cfg = (f'--oem 3 --psm {psm} '
                   f'-c tessedit_char_whitelist={_PLATE_CHARS}')
            try:
                txt = _clean(self._pt.image_to_string(bw, config=cfg))
                if len(txt) > len(best):
                    best = txt
            except Exception:
                pass
        return best


# ── Engine 4: EasyOCR (general-purpose fallback) ─────────────────────────────
class _EasyOCR:
    NAME = "EasyOCR"

    def __init__(self):
        import easyocr
        self._r = easyocr.Reader(['en'], gpu=False)
        print(f"[OCR] ✔ {self.NAME} ready (fallback)")

    def read(self, plate_img: np.ndarray) -> str:
        if plate_img is None or plate_img.size == 0:
            return ""
        bw  = _enhance_plate(plate_img)
        res = self._r.readtext(bw,
                               allowlist=_PLATE_CHARS,
                               detail=0, paragraph=True)
        return _clean(''.join(res))


# ── Public facade ─────────────────────────────────────────────────────────────
class PlateOCR:
    """
    Tries OCR engines in priority order and uses the first that loads.
    Pass --ocr-engine <name> to force a specific engine.
    """
    _ENGINE_ORDER = [_FastPlateOCR, _PaddleOCR, _TesseractOCR, _EasyOCR]
    _ENGINE_NAMES = {
        'fast':      _FastPlateOCR,
        'paddle':    _PaddleOCR,
        'tesseract': _TesseractOCR,
        'easyocr':   _EasyOCR,
    }

    def __init__(self, forced_engine: str = ""):
        self._engine = None
        order = ([self._ENGINE_NAMES[forced_engine]]
                 if forced_engine in self._ENGINE_NAMES
                 else self._ENGINE_ORDER)

        for EngineClass in order:
            try:
                self._engine = EngineClass()
                break
            except Exception as e:
                print(f"[OCR] {EngineClass.NAME} unavailable: {e}")

        if self._engine is None:
            print("[OCR] ⚠  No OCR engine loaded!\n"
                  "       Install one of:\n"
                  "         pip install fast-plate-ocr onnxruntime\n"
                  "         pip install paddlepaddle paddleocr\n"
                  "         sudo apt install tesseract-ocr && pip install pytesseract\n"
                  "         pip install easyocr")

    @property
    def engine_name(self) -> str:
        return self._engine.NAME if self._engine else "none"

    def read(self, plate_img: np.ndarray) -> str:
        if self._engine is None:
            return ""
        return self._engine.read(plate_img)

# ══════════════════════════════════════════════════════════════════════════════
#  VIDEO WRITER HELPER
# ══════════════════════════════════════════════════════════════════════════════

class VideoWriter:
    """
    Thin wrapper around cv.VideoWriter.
    Automatically picks the best available codec (H.264 → mp4v → XVID).
    """
    _CODECS = ['avc1', 'mp4v', 'XVID']

    def __init__(self, path: str, fps: float, width: int, height: int):
        self.path   = path
        self.writer = None
        fourcc = None
        for codec in self._CODECS:
            fourcc = cv.VideoWriter_fourcc(*codec)
            w = cv.VideoWriter(path, fourcc, fps, (width, height))
            if w.isOpened():
                self.writer = w
                print(f"[VideoWriter] codec={codec}  →  {path}")
                break
            w.release()
        if self.writer is None:
            print(f"[VideoWriter] ⚠ Could not open writer for {path}. "
                  "Annotated video will NOT be saved.")

    def write(self, frame: np.ndarray):
        if self.writer:
            self.writer.write(frame)

    def release(self):
        if self.writer:
            self.writer.release()
            print(f"[VideoWriter] Saved → {self.path}")


# ══════════════════════════════════════════════════════════════════════════════
#  CAMERA / VIDEO CAPTURE THREAD
# ══════════════════════════════════════════════════════════════════════════════

frame_q: queue.Queue = queue.Queue(maxsize=2)

def camera_thread(cap_type: str, cap_num: str):
    """Live-camera capture thread (usb / rtsp / mipi).
    For 'video' type use run_video() instead — no thread needed."""
    if cap_type == "usb":
        cap = cv.VideoCapture(int(cap_num), cv.CAP_V4L2)
        cap.set(cv.CAP_PROP_FRAME_WIDTH,  640)
        cap.set(cv.CAP_PROP_FRAME_HEIGHT, 480)
    elif cap_type == "rtsp":
        url = f"{cap_num}?tcp&buffer_size=0&fflags=nobuffer&flags=low_delay"
        cap = cv.VideoCapture(url, cv.CAP_FFMPEG)
        cap.set(cv.CAP_PROP_BUFFERSIZE, 1)
    elif cap_type == "mipi":
        pipeline = (
            f"v4l2src device=/dev/video{cap_num} io-mode=dmabuf "
            f"! video/x-raw,format=NV12,width=1920,height=1080,framerate=30/1 "
            f"! queue ! videoconvert ! appsink"
        )
        cap = cv.VideoCapture(pipeline, cv.CAP_GSTREAMER)
    else:
        sys.exit(f"Unsupported camera type '{cap_type}'")

    while cap.isOpened():
        for _ in range(4):        # drain stale frames
            cap.grab()
        ret, frame = cap.read()
        if ret:
            try:
                frame_q.put_nowait(frame)
            except queue.Full:
                pass
    cap.release()

# ══════════════════════════════════════════════════════════════════════════════
#  SAVE & LOG
# ══════════════════════════════════════════════════════════════════════════════

def save_detection(frame, plate_crop, text, ptype, state, conf, vname,
                   frame_no: int = -1):
    ts      = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    display = fmt_plate(text, ptype)
    fp_f    = OUTPUT_DIR / f"frame_{ts}_{text}.jpg"
    fp_p    = OUTPUT_DIR / f"plate_{ts}_{text}.jpg"
    cv.imwrite(str(fp_f), frame)
    cv.imwrite(str(fp_p), plate_crop)

    entry = dict(timestamp=ts, plate_raw=text, plate_formatted=display,
                 plate_type=ptype, state_code=state, confidence=conf,
                 vehicle=vname, frame=str(fp_f), plate=str(fp_p))
    if frame_no >= 0:
        entry["frame_number"] = frame_no

    detections_log.append(entry)
    with open(LOG_FILE, 'w') as fh:
        json.dump(detections_log, fh, indent=2)

    fn_str = f"  🎞   Frame#      : {frame_no}\n" if frame_no >= 0 else ""
    print(f"\n{'═'*52}")
    print(f"  🚗  Vehicle     : {vname}")
    print(f"  🔢  Plate       : {display}")
    print(f"  📍  State       : {state}")
    print(f"  🏷   Type        : {ptype}")
    print(f"  ✅  Confidence  : {conf}")
    print(fn_str, end="")
    print(f"  💾  Saved       : {fp_p.name}")
    print(f"{'═'*52}\n")

# ══════════════════════════════════════════════════════════════════════════════
#  DRAW HELPERS
# ══════════════════════════════════════════════════════════════════════════════

C_VEH  = (255, 140, 0)
C_CONF = {"HIGH": (0,220,0), "MEDIUM": (0,190,255), "LOW": (0,0,220)}

def _label_bg(img, x, y, text, color, font_scale=0.55, thickness=2):
    (tw, th), bl = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX,
                                  font_scale, thickness)
    cv.rectangle(img, (x, y-th-bl-2), (x+tw+4, y+2), color, -1)
    cv.putText(img, text, (x+2, y-bl),
               cv.FONT_HERSHEY_SIMPLEX, font_scale, (0,0,0), thickness)

def draw_vehicle_box(img, x1,y1,x2,y2, label):
    cv.rectangle(img, (x1,y1),(x2,y2), C_VEH, 2)
    _label_bg(img, x1, y1, label, C_VEH)

def draw_plate_box(img, x1,y1,x2,y2, label, conf_level):
    color = C_CONF.get(conf_level, (255,255,255))
    cv.rectangle(img, (x1,y1),(x2,y2), color, 2)
    # Label below the plate box
    (tw,th), bl = cv.getTextSize(label, cv.FONT_HERSHEY_SIMPLEX, 0.65, 2)
    cv.rectangle(img, (x1, y2),(x1+tw+6, y2+th+bl+4), color, -1)
    cv.putText(img, label, (x1+3, y2+th+2),
               cv.FONT_HERSHEY_SIMPLEX, 0.65, (0,0,0), 2)

def draw_hud(img, fps, total, mode: str = "live"):
    h, w = img.shape[:2]
    ov = img.copy()
    cv.rectangle(ov,(0,0),(w,50),(0,0,0),-1)
    cv.addWeighted(ov, 0.55, img, 0.45, 0, img)
    cv.putText(img, f"FPS: {fps:.1f}", (12,35),
               cv.FONT_HERSHEY_SIMPLEX, 0.85, (0,255,255), 2)
    cv.putText(img, f"Plates Saved: {total}", (185,35),
               cv.FONT_HERSHEY_SIMPLEX, 0.85, (0,255,80), 2)
    label = "[Q] Quit" if mode == "live" else "VIDEO"
    cv.putText(img, label, (w-130,35),
               cv.FONT_HERSHEY_SIMPLEX, 0.65, (180,180,180), 1)

def draw_hud_video(img, frame_no: int, total_frames: int,
                   fps: float, total_saved: int):
    """HUD with progress bar for video-file mode."""
    h, w = img.shape[:2]

    # Top bar
    ov = img.copy()
    cv.rectangle(ov,(0,0),(w,50),(0,0,0),-1)
    cv.addWeighted(ov, 0.55, img, 0.45, 0, img)
    cv.putText(img, f"FPS: {fps:.1f}", (12,35),
               cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,255), 2)
    cv.putText(img, f"Plates Saved: {total_saved}", (185,35),
               cv.FONT_HERSHEY_SIMPLEX, 0.8, (0,255,80), 2)

    # Frame counter  top-right
    pct  = frame_no / max(total_frames, 1)
    info = f"{frame_no}/{total_frames}  ({pct*100:.1f}%)"
    (tw,_),_ = cv.getTextSize(info, cv.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv.putText(img, info, (w-tw-10, 35),
               cv.FONT_HERSHEY_SIMPLEX, 0.6, (200,200,200), 1)

    # Progress bar at very bottom
    bar_h   = 6
    bar_y   = h - bar_h
    bar_w   = int(w * pct)
    cv.rectangle(img, (0, bar_y), (w, h),      (40, 40, 40), -1)
    cv.rectangle(img, (0, bar_y), (bar_w, h),  (0, 200, 80), -1)

# ══════════════════════════════════════════════════════════════════════════════
#  MAIN
# ══════════════════════════════════════════════════════════════════════════════

def main():
    ap = argparse.ArgumentParser(
        description="Vehicle + Indian LPR using two asnn NBG models")
    ap.add_argument("--vehicle-library", required=True,
                    help="Path to libnn_yolov8n.so")
    ap.add_argument("--vehicle-model",   required=True,
                    help="Path to yolov8n.nb")
    ap.add_argument("--plate-library",   required=True,
                    help="Path to plate.so")
    ap.add_argument("--plate-model",     required=True,
                    help="Path to plate.nb")
    # ── source ───────────────────────────────────────────────────────────────
    ap.add_argument("--type",   required=True,
                    help="Source type: usb / rtsp / mipi / video")
    ap.add_argument("--device", default="",
                    help="Device index or RTSP URL  (usb/rtsp/mipi)")
    ap.add_argument("--input",  default="",
                    help="Input MP4 path            (video mode)")
    ap.add_argument("--output", default="",
                    help="Output MP4 path           (video mode, optional)")
    # ── tuning ───────────────────────────────────────────────────────────────
    ap.add_argument("--level",  default="0",
                    help="asnn log level 0/1/2")
    ap.add_argument("--vehicle-conf", type=float, default=0.45,
                    help="Vehicle score threshold  (default 0.45)")
    ap.add_argument("--plate-conf",   type=float, default=0.35,
                    help="Plate score threshold    (default 0.35)")
    ap.add_argument("--cooldown",     type=float, default=5.0,
                    help="Live: seconds before re-saving same plate (default 5)")
    ap.add_argument("--frame-cooldown", type=int, default=30,
                    help="Video: frames before re-saving same plate (default 30)")
    ap.add_argument("--skip",         type=int, default=1,
                    help="Video: process every Nth frame (default 1 = all)")
    ap.add_argument("--no-display",   action="store_true",
                    help="Video: skip imshow (headless / faster processing)")
    ap.add_argument("--ocr-engine",   default="",
                    choices=["", "fast", "paddle", "tesseract", "easyocr"],
                    help="Force OCR engine. Default: auto (fast → paddle → tesseract → easyocr)")
    args = ap.parse_args()

    # ── validate model paths ─────────────────────────────────────────────────
    for p in [args.vehicle_library, args.vehicle_model,
              args.plate_library,   args.plate_model]:
        if not os.path.exists(p):
            sys.exit(f"[ERROR] File not found: {p}")

    # ── validate source args ─────────────────────────────────────────────────
    VIDEO_MODE = args.type == "video"
    if VIDEO_MODE:
        if not args.input:
            sys.exit("[ERROR] --type video requires --input <file.mp4>")
        if not os.path.exists(args.input):
            sys.exit(f"[ERROR] Input video not found: {args.input}")
    else:
        if not args.device:
            sys.exit("[ERROR] --device is required for live camera modes")

    level = int(args.level) if args.level in ['1','2'] else 0

    # ── Load models ──────────────────────────────────────────────────────────
    print("\n[1/4] Loading YOLOv8n vehicle model …")
    vehicle_nn = asnn('Electron')
    print(f"      asnn v{vehicle_nn.get_nn_version()}")
    vehicle_nn.nn_init(library=args.vehicle_library,
                       model=args.vehicle_model, level=level)
    print("      ✔ Vehicle model loaded.")

    print("[2/4] Loading plate detection model …")
    plate_nn = asnn('Electron')
    plate_nn.nn_init(library=args.plate_library,
                     model=args.plate_model, level=level)
    print("      ✔ Plate model loaded.")

    print("[3/4] Initialising OCR …")
    ocr = PlateOCR(forced_engine=args.ocr_engine)
    print(f"      Active engine : {ocr.engine_name}")

    # ── Open source ──────────────────────────────────────────────────────────
    if VIDEO_MODE:
        print(f"[4/4] Opening video file: {args.input}")
        cap = cv.VideoCapture(args.input)
        if not cap.isOpened():
            sys.exit(f"[ERROR] Cannot open video: {args.input}")

        src_fps    = cap.get(cv.CAP_PROP_FPS) or 25.0
        src_w      = int(cap.get(cv.CAP_PROP_FRAME_WIDTH))
        src_h      = int(cap.get(cv.CAP_PROP_FRAME_HEIGHT))
        total_frames = int(cap.get(cv.CAP_PROP_FRAME_COUNT))

        # Determine output path
        out_path = args.output
        if not out_path:
            in_p   = Path(args.input)
            out_path = str(in_p.parent / (in_p.stem + "_annotated.mp4"))

        writer = VideoWriter(out_path, src_fps, src_w, src_h)

        print(f"      Resolution : {src_w}×{src_h}  |  FPS : {src_fps:.2f}"
              f"  |  Frames : {total_frames}")
        print(f"      Output     : {out_path}")
        print(f"      Skip every : {args.skip} frame(s)")
        print(f"      Display    : {'OFF (headless)' if args.no_display else 'ON'}")
    else:
        print(f"[4/4] Starting camera ({args.type} : {args.device}) …")
        print(f"      Display    : {'OFF (headless)' if args.no_display else 'ON  — press Q in window to quit'}")
        t = threading.Thread(target=camera_thread,
                             args=(args.type, args.device), daemon=True)
        t.start()
        time.sleep(1.5)

    SHOW = not args.no_display   # single flag used everywhere below
    print(f"\n[DISPLAY] {'ON  — press Q to quit' if SHOW else 'OFF (headless mode)'}")
    print("[READY] Running …\n")

    if SHOW:
        cv.namedWindow("Vehicle & Plate Detection", cv.WINDOW_NORMAL)
        cv.resizeWindow("Vehicle & Plate Detection", 960, 540)

    # ── Shared state ─────────────────────────────────────────────────────────
    frame_count  = 0
    total_saved  = 0
    fps_start    = time.time()
    fps_val      = 0.0
    vote_buf     = PlateVoteBuffer()
    # saved_plates: plate_text → last saved frame_no (video) or time (live)
    saved_plates: dict = {}

    # ════════════════════════════════════════════════════════════════════════
    #  INFERENCE CORE  (shared by both modes)
    # ════════════════════════════════════════════════════════════════════════
    def process_frame(frame, frame_no: int = -1):
        nonlocal total_saved

        display = frame.copy()
        fh, fw  = frame.shape[:2]

        # ── Stage 1 : Vehicle detection ──────────────────────────────────
        v_inp  = preprocess(frame)
        v_data = vehicle_nn.nn_inference(
            [v_inp],
            platform='ONNX', reorder='2 1 0',
            output_tensor=3,
            output_format=output_format.OUT_FORMAT_FLOAT32)

        v_raw = [v_data[2], v_data[1], v_data[0]]

        v_boxes, v_scores, v_cls = decode_outputs(
            v_raw,
            listsize   = V8_LISTSIZE,
            num_cls    = V8_NUM_CLS,
            grids      = (V8_GRID0, V8_GRID1, V8_GRID2),
            obj_thresh = args.vehicle_conf,
        )

        vehicles = []
        if v_boxes is not None:
            v_boxes = np.clip(v_boxes, 0, 1)
            v_boxes, v_scores, v_cls = nms_per_class(
                v_boxes, v_scores, v_cls, V8_NMS_THRESH)
            if v_boxes is not None:
                for box, sc, cid in zip(v_boxes, v_scores, v_cls):
                    cid = int(cid)
                    if cid not in VEHICLE_CLASSES:
                        continue
                    x1 = int(box[0]*fw); y1 = int(box[1]*fh)
                    x2 = int(box[2]*fw); y2 = int(box[3]*fh)
                    if x2-x1 < 30 or y2-y1 < 30:
                        continue
                    vname = VEHICLE_CLASSES[cid]
                    vehicles.append((x1,y1,x2,y2,vname,float(sc)))
                    draw_vehicle_box(display, x1,y1,x2,y2,
                                     f"{vname} {sc:.2f}")

        # ── Stage 2 : Plate detection per vehicle ROI ─────────────────────
        for (vx1,vy1,vx2,vy2,vname,vscore) in vehicles:
            roi_y1  = vy1 + int((vy2-vy1)*0.4)
            roi_img = frame[roi_y1:vy2, vx1:vx2]
            if roi_img.size == 0:
                continue

            p_inp  = preprocess(roi_img)
            p_data = plate_nn.nn_inference(
                [p_inp],
                platform='ONNX', reorder='2 1 0',
                output_tensor=3,
                output_format=output_format.OUT_FORMAT_FLOAT32)

            p_raw = [p_data[2], p_data[1], p_data[0]]

            p_boxes, p_scores, _ = decode_outputs(
                p_raw,
                listsize   = PL_LISTSIZE,
                num_cls    = PL_NUM_CLS,
                grids      = (PL_GRID0, PL_GRID1, PL_GRID2),
                obj_thresh = args.plate_conf,
            )

            if p_boxes is None:
                continue

            rh, rw = roi_img.shape[:2]

            for pbox, pscore in zip(p_boxes, p_scores):
                px1 = int(np.clip(pbox[0]*rw, 0, rw-1))
                py1 = int(np.clip(pbox[1]*rh, 0, rh-1))
                px2 = int(np.clip(pbox[2]*rw, 0, rw-1))
                py2 = int(np.clip(pbox[3]*rh, 0, rh-1))

                pw, ph = px2-px1, py2-py1
                if pw < 40 or ph < 12:
                    continue
                if not (1.0 <= pw/max(ph,1) <= 8.0):
                    continue

                plate_crop = roi_img[py1:py2, px1:px2]

                # ── Stage 3 : OCR ─────────────────────────────────────────
                raw_text   = ocr.read(plate_crop)
                validated  = validate_indian_plate(raw_text)

                # Absolute coords for both display and vote-tracker
                abs_x1 = vx1 + px1;  abs_y1 = roi_y1 + py1
                abs_x2 = vx1 + px2;  abs_y2 = roi_y1 + py2
                abs_box = (abs_x1, abs_y1, abs_x2, abs_y2)

                if validated:
                    text, ptype, state, conf_level = validated

                    # ── Stage 4 : Vote accumulation ───────────────────────
                    winner = vote_buf.add_vote(abs_box, text, frame_no)

                    # Always draw the current reading while voting
                    label = fmt_plate(text, ptype)
                    draw_plate_box(display,
                                   abs_x1, abs_y1, abs_x2, abs_y2,
                                   f"⏳{label}" if winner is None else label,
                                   conf_level)

                    # ── Stage 5 : Save once vote winner confirmed ─────────
                    if winner is not None:
                        w_result = validate_indian_plate(winner)
                        if w_result:
                            wtext, wptype, wstate, wconf = w_result

                            if VIDEO_MODE:
                                last = saved_plates.get(wtext, -9999)
                                should_save = (frame_no - last) >= args.frame_cooldown
                            else:
                                last = saved_plates.get(wtext, 0.0)
                                should_save = (time.time() - last) >= args.cooldown

                            if should_save:
                                saved_plates[wtext] = (frame_no if VIDEO_MODE
                                                        else time.time())
                                total_saved += 1
                                save_detection(frame, plate_crop,
                                               wtext, wptype, wstate,
                                               wconf, vname,
                                               frame_no=frame_no)
                else:
                    # Draw unrecognised in dim grey — no vote, no save
                    norm = normalize_plate(raw_text)[:12]
                    if norm:
                        draw_plate_box(display,
                                       abs_x1, abs_y1, abs_x2, abs_y2,
                                       f"?{norm}", "LOW")

        # Prune stale plate trackers
        vote_buf.prune(frame_no)

        return display

    # ════════════════════════════════════════════════════════════════════════
    #  VIDEO FILE LOOP
    # ════════════════════════════════════════════════════════════════════════
    if VIDEO_MODE:
        proc_start = time.time()
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame_count += 1

            # Skip frames if requested
            if args.skip > 1 and (frame_count % args.skip) != 0:
                # Still write original (un-annotated) frame to keep sync
                if writer:
                    writer.write(frame)
                continue

            # FPS estimate
            if frame_count % 20 == 0:
                fps_val   = 20.0 / (time.time() - fps_start)
                fps_start = time.time()

            display = process_frame(frame, frame_no=frame_count)

            draw_hud_video(display, frame_count, total_frames,
                           fps_val, total_saved)

            writer.write(display)

            if SHOW:
                cv.imshow("Vehicle & Plate Detection", display)
                key = cv.waitKey(1) & 0xFF
                if key == ord('q'):
                    print("\n[INFO] Interrupted by user.")
                    break

        cap.release()
        writer.release()

        elapsed = time.time() - proc_start
        print(f"\n[DONE] Processed {frame_count} frames in {elapsed:.1f}s "
              f"({frame_count/elapsed:.1f} fps)")
        print(f"[DONE] Total plates saved : {total_saved}")
        print(f"[DONE] Annotated video    : {out_path}")
        print(f"[DONE] Detection log      : {LOG_FILE}")

    # ════════════════════════════════════════════════════════════════════════
    #  LIVE CAMERA LOOP
    # ════════════════════════════════════════════════════════════════════════
    #  LIVE CAMERA LOOP
    # ════════════════════════════════════════════════════════════════════════
    else:
        if not SHOW:
            print("[INFO] Headless mode — press Ctrl+C to stop.\n")
        while True:
            try:
                frame = frame_q.get(timeout=2)
            except queue.Empty:
                print("[WARN] No frame received."); continue
            except KeyboardInterrupt:
                break

            frame_count += 1
            if frame_count % 20 == 0:
                fps_val   = 20.0 / (time.time() - fps_start)
                fps_start = time.time()
                if not SHOW:
                    print(f"[INFO] fps={fps_val:.1f}  plates_saved={total_saved}",
                          flush=True)

            display = process_frame(frame)

            if SHOW:
                draw_hud(display, fps_val, total_saved, mode="live")
                cv.imshow("Vehicle & Plate Detection", display)
                if cv.waitKey(1) & 0xFF == ord('q'):
                    break

        print(f"\n[DONE] Total plates saved : {total_saved}")
        print(f"[DONE] Log              : {LOG_FILE}")

    if SHOW:
        cv.destroyAllWindows()


if __name__ == '__main__':
    main()
