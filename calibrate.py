

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, asdict
from typing import List, Optional

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from pipeline.landmark_detector import FaceLandmarkDetector, FaceResult
from utils.visualize import plot_ear_timeline

_FONT  = cv2.FONT_HERSHEY_SIMPLEX


# ── Result ────────────────────────────────────────────────────────────

@dataclass
class CalibrationResult:
    mean_open_ear:        float
    std_open_ear:         float
    mean_closed_ear:      float
    std_closed_ear:       float
    recommended_threshold: float
    n_open_frames:        int
    n_blink_samples:      int
    detector_backend:     str

    def summary(self) -> str:
        default = 0.21
        diff    = abs(self.recommended_threshold - default)
        note    = ("matches default" if diff < 0.02
                   else f"{'↑' if self.recommended_threshold > default else '↓'} "
                        f"from default by {diff:.3f} — ADJUST CONFIG")
        return (
            f"\n{'─'*52}\n"
            f"  Calibration Result\n"
            f"{'─'*52}\n"
            f"  Open-eye EAR  : {self.mean_open_ear:.4f}  ± {self.std_open_ear:.4f}\n"
            f"  Closed EAR    : {self.mean_closed_ear:.4f}  ± {self.std_closed_ear:.4f}\n"
            f"  Separation    : {self.mean_open_ear - self.mean_closed_ear:.4f}\n"
            f"  Recommended   : {self.recommended_threshold:.4f}  ({note})\n"
            f"  Default (0.21): {'✓ fine' if diff < 0.02 else '✗ adjust'}\n"
            f"{'─'*52}\n\n"
            f"  To use your threshold, edit pipeline/blink_detector.py:\n"
            f"    EAR_CLOSED_THRESH = {self.recommended_threshold:.3f}\n"
            f"  Or pass --ear-thresh {self.recommended_threshold:.3f} to main.py\n"
        )


# ── HUD helpers ───────────────────────────────────────────────────────

def _put(frame, text, y, color=(220, 220, 220), scale=0.55, bold=False):
    cv2.putText(frame, text, (14, y), _FONT, scale, color,
                2 if bold else 1, cv2.LINE_AA)


def _progress_bar(frame, pct, y=38, color=(0, 200, 80)):
    w = frame.shape[1]
    bw = w - 28
    cv2.rectangle(frame, (14, y), (14+bw, y+10), (50, 50, 50), -1)
    cv2.rectangle(frame, (14, y), (14+int(bw*pct), y+10), color, -1)


def _panel(frame, h=60, alpha=0.55):
    ov = frame.copy()
    cv2.rectangle(ov, (0, 0), (frame.shape[1], h), (0, 0, 0), -1)
    cv2.addWeighted(ov, alpha, frame, 1-alpha, 0, frame)


# ── Main calibration function ─────────────────────────────────────────

def run_calibration(
    source:        int   = 0,
    output_path:   str   = "",
    show_plot:     bool  = False,
    open_frames:   int   = 240,
    n_blinks:      int   = 5,
    eye_size:      int   = 24,
) -> CalibrationResult:

    detector = FaceLandmarkDetector(eye_size=eye_size)
    cap      = cv2.VideoCapture(source)
    if not cap.isOpened():
        print("ERROR: Cannot open camera.")
        sys.exit(1)

    cv2.namedWindow("EAR Calibration", cv2.WINDOW_NORMAL)
    cv2.resizeWindow("EAR Calibration", 760, 500)

    open_ears:   List[float] = []
    closed_ears: List[float] = []
    ear_timeline: List[float] = []

    # ── Phase 1: Open-eye baseline ────────────────────────────────────

    print(f"\n  Phase 1: Collecting {open_frames} open-eye frames…")
    print("  Keep your eyes open and look at the camera.\n")

    while len(open_ears) < open_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame = cv2.flip(frame, 1)
        face  = detector.detect(frame)
        ear_val = face.mean_ear if face else 0.0

        if face:
            open_ears.append(ear_val)
            ear_timeline.append(ear_val)

        pct = len(open_ears) / open_frames
        _panel(frame, 70)
        _put(frame, "Phase 1 / 2  —  Keep eyes OPEN, look at camera", 22,
             color=(210, 210, 210), scale=0.52)
        _progress_bar(frame, pct, y=34, color=(0, 180, 80))
        _put(frame, f"Frames: {len(open_ears)}/{open_frames}   EAR: {ear_val:.4f}",
             58, color=(0, 180, 80), scale=0.46)

        cv2.imshow("EAR Calibration", frame)
        if cv2.waitKey(1) & 0xFF in (ord('q'), 27):
            break

    mean_open = float(np.mean(open_ears))  if open_ears  else 0.30
    std_open  = float(np.std(open_ears))   if open_ears  else 0.02
    print(f"  Open EAR: {mean_open:.4f} ± {std_open:.4f}\n")

    # ── Phase 2: Prompted blinks ──────────────────────────────────────

    print(f"  Phase 2: {n_blinks} prompted blinks…")
    print("  Blink naturally when the countdown reaches zero.\n")

    for blink_num in range(1, n_blinks + 1):

        # 3-second countdown
        for count in range(3, 0, -1):
            deadline = time.time() + 1.0
            while time.time() < deadline:
                ret, frame = cap.read()
                if not ret:
                    break
                frame = cv2.flip(frame, 1)
                _panel(frame, 80)
                _put(frame,
                     f"Phase 2 / 2  —  Blink {blink_num}/{n_blinks}  in  {count}…",
                     36, color=(210, 210, 210), scale=0.62, bold=True)
                _put(frame, "Natural blink — close fully then open",
                     60, color=(140, 140, 140), scale=0.44)
                cv2.imshow("EAR Calibration", frame)
                cv2.waitKey(30)

        # Capture 35 frames around the blink
        blink_window: List[float] = []
        for _ in range(35):
            ret, frame = cap.read()
            if not ret:
                break
            frame = cv2.flip(frame, 1)
            face  = detector.detect(frame)
            if face:
                blink_window.append(face.mean_ear)
                ear_timeline.append(face.mean_ear)

            _panel(frame, 60)
            _put(frame, f"Recording blink {blink_num}/{n_blinks}…",
                 36, color=(0, 180, 220), scale=0.58, bold=True)
            _progress_bar(frame, blink_num/n_blinks, y=46,
                          color=(0, 160, 220))
            cv2.imshow("EAR Calibration", frame)
            cv2.waitKey(1)

        if blink_window:
            min_ear = min(blink_window)
            closed_ears.append(min_ear)
            print(f"    Blink {blink_num}: min EAR = {min_ear:.4f}")

    cap.release()
    cv2.destroyAllWindows()
    detector.close()

    # ── Compute threshold ─────────────────────────────────────────────

    mean_closed = float(np.mean(closed_ears)) if closed_ears else 0.14
    std_closed  = float(np.std(closed_ears))  if closed_ears else 0.02

    gap         = mean_open - mean_closed
    threshold   = mean_closed + gap * 0.65
    threshold   = round(float(np.clip(threshold, 0.13, 0.30)), 4)

    result = CalibrationResult(
        mean_open_ear        = round(mean_open,   4),
        std_open_ear         = round(std_open,    4),
        mean_closed_ear      = round(mean_closed, 4),
        std_closed_ear       = round(std_closed,  4),
        recommended_threshold= threshold,
        n_open_frames        = len(open_ears),
        n_blink_samples      = len(closed_ears),
        detector_backend     = detector.backend,
    )

    print(result.summary())

    if output_path:
        os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
        with open(output_path, "w") as f:
            json.dump(asdict(result), f, indent=2)
        print(f"  Saved → {output_path}")

    if show_plot and ear_timeline:
        plot_ear_timeline(
            ear_timeline, threshold, mean_open, mean_closed,
            save_path="models/ear_calibration.png",
        )

    return result


# ── CLI ───────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="EAR Threshold Calibration")
    p.add_argument("--output",      default="", help="Save JSON result")
    p.add_argument("--plot",        action="store_true",
                   help="Save EAR timeline plot to models/ear_calibration.png")
    p.add_argument("--open-frames", type=int,   default=240,
                   help="Open-eye frames to collect (default 240 ≈ 8s @ 30fps)")
    p.add_argument("--blinks",      type=int,   default=5,
                   help="Number of prompted blinks (default 5)")
    p.add_argument("--camera",      type=int,   default=0)
    args = p.parse_args()
    os.makedirs("models", exist_ok=True)
    run_calibration(
        source=args.camera,
        output_path=args.output,
        show_plot=args.plot,
        open_frames=args.open_frames,
        n_blinks=args.blinks,
    )


if __name__ == "__main__":
    main()
