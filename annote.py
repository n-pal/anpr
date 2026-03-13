#!/usr/bin/env python3
"""
annotate_best.py
────────────────
Reads plate_captures/detections.json produced by vehicle_plate_recognition.py,
picks the BEST detection (HIGH > MEDIUM > LOW, latest frame wins on tie),
and renders a clean annotated summary image:

  ┌──────────────────────────────────────────────┐
  │  Full frame (with vehicle + plate boxes)     │
  │                                              │
  ├──────────────────┬───────────────────────────┤
  │  Plate crop      │  Detection details card   │
  │  (zoomed ×4)     │  Plate  : UK-07-CA-9035   │
  │                  │  State  : UK (Uttarakhand) │
  │                  │  Type   : Standard         │
  │                  │  Conf   : HIGH ✓           │
  │                  │  Vehicle: Bus              │
  │                  │  Frame  : 262              │
  └──────────────────┴───────────────────────────┘

Usage:
    python annotate_best.py                          # uses ./plate_captures/
    python annotate_best.py --log path/to/detections.json
    python annotate_best.py --out best_result.jpg
    python annotate_best.py --all                    # annotate every detection
"""

import argparse
import json
import os
import sys
from pathlib import Path

import cv2 as cv
import numpy as np

# ── State code → full name ────────────────────────────────────────────────────
STATE_NAMES = {
    "AN": "Andaman & Nicobar", "AP": "Andhra Pradesh",
    "AR": "Arunachal Pradesh",  "AS": "Assam",
    "BR": "Bihar",              "CG": "Chhattisgarh",
    "CH": "Chandigarh",         "DD": "Daman & Diu",
    "DL": "Delhi",              "DN": "Dadra & Nagar Haveli",
    "GA": "Goa",                "GJ": "Gujarat",
    "HP": "Himachal Pradesh",   "HR": "Haryana",
    "JH": "Jharkhand",          "JK": "Jammu & Kashmir",
    "KA": "Karnataka",          "KL": "Kerala",
    "LA": "Ladakh",             "LD": "Lakshadweep",
    "MH": "Maharashtra",        "ML": "Meghalaya",
    "MN": "Manipur",            "MP": "Madhya Pradesh",
    "MZ": "Mizoram",            "NL": "Nagaland",
    "OD": "Odisha",             "PB": "Punjab",
    "PY": "Puducherry",         "RJ": "Rajasthan",
    "SK": "Sikkim",             "TN": "Tamil Nadu",
    "TR": "Tripura",            "TS": "Telangana",
    "UK": "Uttarakhand",        "UP": "Uttar Pradesh",
    "WB": "West Bengal",        "BH": "Bharat Series",
}

CONF_RANK  = {"HIGH": 3, "MEDIUM": 2, "LOW": 1}
CONF_COLOR = {"HIGH": (0, 200, 60), "MEDIUM": (0, 180, 255), "LOW": (0, 0, 220)}

# ── Layout constants ──────────────────────────────────────────────────────────
CARD_W       = 1280   # total output width
FRAME_H      = 540    # height of top frame strip
BOTTOM_H     = 260    # height of bottom strip
PLATE_ZOOM_W = 480    # width of zoomed plate panel
MARGIN       = 18
FONT         = cv.FONT_HERSHEY_SIMPLEX


# ── Helpers ───────────────────────────────────────────────────────────────────

def put_text_shadow(img, text, org, scale, color, thickness=2):
    """Draw text with a dark shadow for readability on any background."""
    x, y = org
    cv.putText(img, text, (x+2, y+2), FONT, scale, (0,0,0), thickness+2, cv.LINE_AA)
    cv.putText(img, text, (x,   y  ), FONT, scale, color,   thickness,   cv.LINE_AA)


def text_h(scale, thickness=2):
    (_, h), bl = cv.getTextSize("A", FONT, scale, thickness)
    return h + bl


def draw_rounded_rect(img, pt1, pt2, color, radius=12, thickness=-1):
    """Filled rounded rectangle."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = radius
    cv.rectangle(img, (x1+r, y1), (x2-r, y2), color, thickness)
    cv.rectangle(img, (x1, y1+r), (x2, y2-r), color, thickness)
    for cx, cy in [(x1+r, y1+r), (x2-r, y1+r),
                   (x1+r, y2-r), (x2-r, y2-r)]:
        cv.circle(img, (cx, cy), r, color, thickness)


def load_image(path: str):   # returns np.ndarray or None
    if not path or not os.path.exists(path):
        return None
    img = cv.imread(path)
    return img


def best_detection(log: list) -> dict:
    """Return the highest-confidence, latest-frame detection."""
    if not log:
        return {}
    def sort_key(e):
        return (CONF_RANK.get(e.get("confidence","LOW"), 0),
                e.get("frame_number", 0))
    return sorted(log, key=sort_key)[-1]


# ── Core render ───────────────────────────────────────────────────────────────

def render_annotation(entry: dict, out_path: str):
    """Render a single annotated summary card and save to out_path."""

    plate_fmt  = entry.get("plate_formatted", entry.get("plate_raw", "?"))
    state_code = entry.get("state_code", "?")
    state_name = STATE_NAMES.get(state_code, "Unknown")
    ptype      = entry.get("plate_type", "?")
    conf       = entry.get("confidence", "LOW")
    vehicle    = entry.get("vehicle", "?")
    frame_no   = entry.get("frame_number", -1)
    timestamp  = entry.get("timestamp", "")
    conf_color = CONF_COLOR.get(conf, (200,200,200))

    # ── Load images ───────────────────────────────────────────────────────────
    frame_img = load_image(entry.get("frame", ""))
    plate_img = load_image(entry.get("plate", ""))

    # ── Canvas ────────────────────────────────────────────────────────────────
    total_h = FRAME_H + BOTTOM_H
    canvas  = np.zeros((total_h, CARD_W, 3), dtype=np.uint8)
    canvas[:] = (28, 28, 35)   # near-black background

    # ══ TOP STRIP — full frame ════════════════════════════════════════════════
    if frame_img is not None:
        fh, fw = frame_img.shape[:2]
        scale  = min(CARD_W / fw, FRAME_H / fh)
        nw, nh = int(fw * scale), int(fh * scale)
        resized = cv.resize(frame_img, (nw, nh), interpolation=cv.INTER_AREA)
        x_off  = (CARD_W - nw) // 2
        y_off  = (FRAME_H - nh) // 2
        canvas[y_off:y_off+nh, x_off:x_off+nw] = resized

        # Dim overlay at bottom of frame strip for label
        ov = canvas[FRAME_H-44:FRAME_H, :].copy()
        cv.rectangle(ov, (0,0), (CARD_W,44), (0,0,0), -1)
        cv.addWeighted(ov, 0.55, canvas[FRAME_H-44:FRAME_H, :], 0.45, 0,
                       canvas[FRAME_H-44:FRAME_H, :])
        put_text_shadow(canvas, f"Frame #{frame_no}  |  {timestamp[:15]}",
                        (MARGIN, FRAME_H-14), 0.55, (200,200,200))
    else:
        # No frame image — show placeholder
        cv.rectangle(canvas, (0,0), (CARD_W, FRAME_H), (45,45,52), -1)
        put_text_shadow(canvas, "Frame image not found",
                        (CARD_W//2 - 160, FRAME_H//2), 0.8, (120,120,120))

    # Divider line
    cv.line(canvas, (0, FRAME_H), (CARD_W, FRAME_H), (60,60,70), 2)

    # ══ BOTTOM STRIP ══════════════════════════════════════════════════════════
    by = FRAME_H   # base y for bottom strip

    # ── Left panel: zoomed plate crop ────────────────────────────────────────
    panel_x2 = PLATE_ZOOM_W + MARGIN * 2

    if plate_img is not None:
        ph, pw = plate_img.shape[:2]
        # Fit into panel keeping aspect ratio
        max_pw = PLATE_ZOOM_W
        max_ph = BOTTOM_H - MARGIN * 2 - 30
        scale  = min(max_pw / pw, max_ph / ph)
        nw, nh = int(pw*scale), int(ph*scale)
        zoomed = cv.resize(plate_img, (nw, nh), interpolation=cv.INTER_LANCZOS4)

        # White border frame
        bw = 3
        framed = cv.copyMakeBorder(zoomed, bw, bw, bw, bw,
                                   cv.BORDER_CONSTANT, value=(255,255,255))
        fh2, fw2 = framed.shape[:2]
        px = MARGIN + (PLATE_ZOOM_W - fw2) // 2
        py = by + MARGIN + (BOTTOM_H - MARGIN*2 - 30 - fh2) // 2
        canvas[py:py+fh2, px:px+fw2] = framed

        # "PLATE CROP" label below image
        label_y = py + fh2 + 14
        put_text_shadow(canvas, "PLATE CROP", (px, label_y), 0.45, (160,160,160))
    else:
        put_text_shadow(canvas, "Plate crop N/A",
                        (MARGIN, by + BOTTOM_H//2), 0.6, (120,120,120))

    # Vertical divider
    cv.line(canvas, (panel_x2, by+8), (panel_x2, by+BOTTOM_H-8), (60,60,70), 1)

    # ── Right panel: info card ────────────────────────────────────────────────
    cx = panel_x2 + MARGIN * 2   # text start x
    cy = by + MARGIN + 10        # text start y
    line_gap = 36

    # ── Big plate number ──────────────────────────────────────────────────────
    # Background pill
    (tw, _), _ = cv.getTextSize(plate_fmt, FONT, 1.4, 3)
    pill_x1 = cx - 8
    pill_y1 = cy - 30
    pill_x2 = cx + tw + 16
    pill_y2 = cy + 8
    draw_rounded_rect(canvas, (pill_x1, pill_y1), (pill_x2, pill_y2),
                      conf_color, radius=8)
    cv.putText(canvas, plate_fmt, (cx, cy),
               FONT, 1.4, (0,0,0), 3, cv.LINE_AA)

    cy += line_gap + 14

    # ── Confidence badge ──────────────────────────────────────────────────────
    badge_text = f"{'[OK]' if conf == 'HIGH' else '[~]'} {conf}"
    (btw, _), _ = cv.getTextSize(badge_text, FONT, 0.65, 2)
    draw_rounded_rect(canvas, (cx-4, cy-20), (cx+btw+8, cy+6),
                      conf_color, radius=5)
    cv.putText(canvas, badge_text, (cx, cy),
               FONT, 0.65, (0,0,0), 2, cv.LINE_AA)
    cy += line_gap

    # ── Detail rows ───────────────────────────────────────────────────────────
    rows = [
        ("State",   f"{state_code}  -  {state_name}"),
        ("Type",    ptype),
        ("Vehicle", vehicle),
        ("Frame",   str(frame_no) if frame_no >= 0 else "-"),
    ]

    label_color  = (140, 140, 160)
    value_color  = (230, 230, 230)
    label_scale  = 0.52
    value_scale  = 0.62

    for label, value in rows:
        put_text_shadow(canvas, f"{label:<8}", (cx, cy),
                        label_scale, label_color, 1)
        vx = cx + 100
        put_text_shadow(canvas, value, (vx, cy),
                        value_scale, value_color, 1)
        cy += line_gap - 4

    # ── Footer watermark ──────────────────────────────────────────────────────
    footer = "Indian ANPR System"
    (fw3, _), _ = cv.getTextSize(footer, FONT, 0.42, 1)
    cv.putText(canvas, footer,
               (CARD_W - fw3 - MARGIN, by + BOTTOM_H - 10),
               FONT, 0.42, (60,60,70), 1, cv.LINE_AA)

    # ── Save ─────────────────────────────────────────────────────────────────
    cv.imwrite(out_path, canvas, [cv.IMWRITE_JPEG_QUALITY, 95])
    print(f"[✓] Saved annotation → {out_path}")
    return canvas


# ── CLI ───────────────────────────────────────────────────────────────────────

def main():
    ap = argparse.ArgumentParser(
        description="Render best-detection annotation card from detections.json")
    ap.add_argument("--log",  default="plate_captures/detections.json",
                    help="Path to detections.json  (default: plate_captures/detections.json)")
    ap.add_argument("--out",  default="best_result.jpg",
                    help="Output image path         (default: best_result.jpg)")
    ap.add_argument("--all",  action="store_true",
                    help="Render one card per detection (saved as best_result_N.jpg)")
    ap.add_argument("--show", action="store_true",
                    help="Display the result in a window after saving")
    args = ap.parse_args()

    if not os.path.exists(args.log):
        sys.exit(f"[ERROR] Log file not found: {args.log}")

    with open(args.log) as f:
        log = json.load(f)

    if not log:
        sys.exit("[ERROR] detections.json is empty — no detections recorded.")

    if args.all:
        # Sort by confidence then frame number
        sorted_log = sorted(log,
                            key=lambda e: (CONF_RANK.get(e.get("confidence","LOW"),0),
                                           e.get("frame_number", 0)))
        base  = Path(args.out).stem
        ext   = Path(args.out).suffix or ".jpg"
        parent = Path(args.out).parent
        for i, entry in enumerate(sorted_log):
            out_p = str(parent / f"{base}_{i+1:02d}_{entry.get('plate_raw','?')}{ext}")
            render_annotation(entry, out_p)
        print(f"\n[DONE] {len(sorted_log)} annotation(s) saved.")
    else:
        entry  = best_detection(log)
        canvas = render_annotation(entry, args.out)

        print(f"\n  Best detection:")
        print(f"  Plate      : {entry.get('plate_formatted', entry.get('plate_raw'))}")
        print(f"  State      : {entry.get('state_code')}  ({STATE_NAMES.get(entry.get('state_code',''), 'Unknown')})")
        print(f"  Confidence : {entry.get('confidence')}")
        print(f"  Frame      : {entry.get('frame_number', '-')}")

        if args.show:
            cv.imshow("Best Detection", canvas)
            print("\n  Press any key to close …")
            cv.waitKey(0)
            cv.destroyAllWindows()


if __name__ == "__main__":
    main()
