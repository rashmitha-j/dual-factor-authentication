"""
Simulation Demo
===============
Runs the full pipeline (CNN prediction → blink detection → challenge evaluation)
without a camera by generating synthetic eye image sequences per challenge.

Each synthetic sequence produces realistic CNN inputs:
  - Open eye:   ellipse + iris + pupil, EAR ≈ 0.30–0.42
  - Closed eye: filled eyelid strip,    EAR ≈ 0.10–0.18

The simulation renders to an OpenCV window showing:
  - Animated face placeholder with blinking cartoon eyes
  - Eye crop panels with CNN confidence bars
  - Full challenge HUD overlay
  - Real CNN inference on each synthetic frame
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from cnn.model import OPEN, CLOSED
from challenge.engine import ChallengeEngine, ChallengeEvaluator, ChallengeType
from pipeline.blink_detector import (
    BlinkDetector, BlinkFrame,
    GAZE_HOLD_FRAMES, WIDE_HOLD_FRAMES, WIDE_EAR_THRESH,
    SLOW_BLINK_MIN_MS, SLOW_BLINK_MAX_MS,
)
from pipeline.landmark_detector import FaceResult
from utils.overlay import (
    draw_eye_crops, draw_ear_gauge, draw_cnn_panel,
    draw_challenge_panel, draw_status_badge,
)

_BG = (28, 28, 32)
_FONT = cv2.FONT_HERSHEY_SIMPLEX


# ── Synthetic eye image generators ───────────────────────────────────

def _make_open_eye(size: int = 24, iris_x_offset: float = 0.0,
                    noise: float = 0.05) -> np.ndarray:
    """Return (1, size, size) float32 open-eye image."""
    img = np.zeros((size, size), np.float32)
    cx, cy = size // 2 + int(iris_x_offset * size * 0.3), size // 2
    # Eyelid surround
    cv2.ellipse(img, (cx, cy), (size//2-1, size//3),   0, 0, 360, 0.82, -1)
    # Iris
    ir = int(size * 0.28)
    cv2.circle(img, (cx, cy), ir,        0.42, -1)
    cv2.circle(img, (cx, cy), int(ir*0.45), 0.05, -1)  # pupil
    cv2.circle(img, (cx - ir//3, cy - ir//3), 2, 0.92, -1)  # highlight
    img += np.random.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)[np.newaxis]


def _make_closed_eye(size: int = 24, noise: float = 0.04) -> np.ndarray:
    """Return (1, size, size) float32 closed-eye image."""
    img = np.zeros((size, size), np.float32)
    cx, cy = size // 2, size // 2
    cv2.ellipse(img, (cx, cy), (size//2-1, size//7), 0, 0, 360, 0.70, -1)
    img += np.random.normal(0, noise, img.shape).astype(np.float32)
    return np.clip(img, 0, 1)[np.newaxis]


# ── Background frame renderer ─────────────────────────────────────────

def _make_background(w: int = 800, h: int = 560) -> np.ndarray:
    frame = np.full((h, w, 3), _BG, dtype=np.uint8)
    # Face oval
    cx, cy = w // 2, h // 2 - 10
    cv2.ellipse(frame, (cx, cy), (130, 160), 0, 0, 360, (52, 52, 58), -1)
    cv2.ellipse(frame, (cx, cy), (130, 160), 0, 0, 360, (72, 72, 78), 1)
    return frame


def _draw_cartoon_eyes(frame, ear_l: float, ear_r: float,
                        iris_x: float = 0.5, h_offset: int = -20):
    H, W = frame.shape[:2]
    cx, cy = W // 2, H // 2 + h_offset

    for side, ear_val in [(-1, ear_l), (1, ear_r)]:
        ex = cx + side * 52
        ey = cy - 18
        ew = 36
        eh = max(2, int(22 * min(1.0, ear_val / 0.38)))

        cv2.ellipse(frame, (ex, ey), (ew//2, eh//2), 0, 0, 360, (215, 215, 210), -1)
        iris_shift = int((iris_x - 0.5) * ew * 0.5)
        ir = max(1, min(eh//2, 9))
        cv2.circle(frame, (ex + iris_shift, ey), ir,           (75, 105, 165), -1)
        cv2.circle(frame, (ex + iris_shift, ey), max(1, ir//2), (10, 10, 10),  -1)
        cv2.circle(frame, (ex + iris_shift - ir//3, ey - ir//3), 2, (240, 240, 240), -1)
        cv2.ellipse(frame, (ex, ey), (ew//2, eh//2), 0, 0, 360, (38, 38, 44), 1)


# ── Per-challenge synthetic sequence generator ────────────────────────

def _challenge_sequence(ctype: ChallengeType, required_blinks: int = 1,
                          fps: int = 30):
    """
    Yield (ear_l, ear_r, iris_x, open_crop, closed_crop_or_none)
    tuples for one complete challenge response.
    """
    rng = np.random.default_rng()
    size = 24

    def open_frame(ix=0.5):
        ear = 0.30 + rng.normal(0, 0.012)
        return max(0.18, ear), max(0.18, ear), ix, _make_open_eye(size, ix-0.5)

    def closed_frame():
        ear = 0.14 + rng.normal(0, 0.008)
        return max(0.08, ear), max(0.08, ear), 0.5, _make_closed_eye(size)

    def blink_sequence(n_blinks: int):
        frames = []
        # Initial open hold
        for _ in range(20): frames.append(open_frame())
        for _ in range(n_blinks):
            for _ in range(4): frames.append(open_frame())   # approach
            for _ in range(4): frames.append(closed_frame()) # closed
            for _ in range(6): frames.append(open_frame())   # reopen
            for _ in range(8): frames.append(open_frame())   # inter-blink gap
        for _ in range(15): frames.append(open_frame())      # tail
        return frames

    if ctype in (ChallengeType.BLINK_ONCE,
                 ChallengeType.BLINK_TWICE,
                 ChallengeType.BLINK_THRICE):
        yield from blink_sequence(required_blinks)

    elif ctype == ChallengeType.SLOW_BLINK:
        for _ in range(15): yield open_frame()
        for _ in range(3):  yield open_frame()               # gradual close
        for _ in range(16): yield closed_frame()             # hold ~530ms @ 30fps
        for _ in range(3):  yield open_frame()               # gradual open
        for _ in range(15): yield open_frame()

    elif ctype in (ChallengeType.LOOK_LEFT, ChallengeType.LOOK_RIGHT):
        ix_target = 0.18 if ctype == ChallengeType.LOOK_LEFT else 0.82
        for _ in range(10): yield open_frame(0.5)            # centre
        for i in range(5):                                   # shift gaze
            ix = 0.5 + (ix_target - 0.5) * (i / 4)
            yield open_frame(ix)
        for _ in range(GAZE_HOLD_FRAMES + 6):                # hold
            yield open_frame(ix_target)
        for _ in range(10): yield open_frame(0.5)            # return

    elif ctype == ChallengeType.OPEN_WIDE:
        for _ in range(10): yield open_frame()
        for i in range(5):                                   # widen
            ear_val = 0.30 + 0.12 * (i / 4) + rng.normal(0, 0.008)
            yield max(0.18, ear_val), max(0.18, ear_val), 0.5, _make_open_eye(size)
        for _ in range(WIDE_HOLD_FRAMES + 6):               # hold wide
            ear_val = 0.42 + rng.normal(0, 0.01)
            yield max(0.30, ear_val), max(0.30, ear_val), 0.5, _make_open_eye(size)
        for _ in range(10): yield open_frame()


# ── Main simulation runner ────────────────────────────────────────────

def run_simulation(verifier) -> "SessionResult":
    from pipeline.verifier import SessionResult

    engine    = verifier.challenge_engine
    blink_det = verifier.blink_detector
    evaluator = verifier.evaluator
    model     = verifier.model
    display   = verifier.display
    timeout   = verifier.challenge_timeout

    engine.reset()
    blink_det.reset()

    challenge = engine.current
    if challenge is None:
        return SessionResult(False, 0, 0, 0, 0.0, 0.0, "no challenges")
    evaluator.set_challenge(challenge)

    W, H = 800, 560
    fps  = 30

    if display:
        cv2.namedWindow("Liveness Verification [DEMO]", cv2.WINDOW_NORMAL)
        cv2.resizeWindow("Liveness Verification [DEMO]", W, H)

    session_start = time.time()
    passed = False

    while not engine.is_complete:
        ch_start = time.time()

        # Build sequence for current challenge
        seq = list(_challenge_sequence(
            challenge.ctype,
            required_blinks=challenge.required_blinks,
            fps=fps,
        ))

        for (ear_l, ear_r, iris_x, eye_crop) in seq:
            frame = _make_background(W, H)
            _draw_cartoon_eyes(frame, ear_l, ear_r, iris_x)

            # Build FaceResult with synthetic data
            face = FaceResult(
                left_eye_crop=eye_crop,
                right_eye_crop=eye_crop,
                left_ear=float(ear_l),
                right_ear=float(ear_r),
                left_iris_x=float(iris_x),
                right_iris_x=float(iris_x),
                landmarks=None,
                backend="synthetic",
            )

            bf = blink_det.process(face)
            time_left = timeout - (time.time() - ch_start)

            if display:
                done, total = engine.progress
                # Use CNN model on the synthetic crop for real inference
                cnn_class, cnn_conf = model.predict(eye_crop)
                draw_eye_crops(
                    frame,
                    eye_crop, eye_crop,
                    cnn_class, cnn_class,
                    cnn_conf, cnn_conf,
                )
                draw_ear_gauge(frame, bf.ear)
                draw_cnn_panel(frame, bf.cnn_conf, bf.cnn_state, bf.ear, fps)
                draw_challenge_panel(
                    frame, challenge,
                    evaluator.progress_label,
                    done, total, time_left, timeout,
                )
                # "DEMO MODE" watermark
                cv2.putText(frame, "DEMO MODE", (W-110, H-12),
                            _FONT, 0.45, (80, 80, 80), 1, cv2.LINE_AA)
                cv2.imshow("Liveness Verification [DEMO]", frame)
                cv2.waitKey(max(1, 1000 // fps))

            if time_left <= 0:
                break

            if evaluator.evaluate(bf):
                next_ch = engine.advance()
                if engine.is_complete:
                    passed = True
                    if display:
                        draw_status_badge(frame, "VERIFIED  ✓", (0, 215, 90))
                        cv2.imshow("Liveness Verification [DEMO]", frame)
                        cv2.waitKey(2000)
                    break
                else:
                    challenge = next_ch
                    evaluator.set_challenge(challenge)
                    break  # move to next challenge's sequence

    if display:
        if not passed:
            frame = _make_background(W, H)
            draw_status_badge(frame, "FAILED  ✗", (60, 60, 220))
            cv2.imshow("Liveness Verification [DEMO]", frame)
            cv2.waitKey(2000)
        cv2.destroyAllWindows()

    elapsed = time.time() - session_start
    done, total = engine.progress
    base   = done / max(1, total)
    speed  = max(0.0, 1.0 - elapsed / (total * timeout + 1e-6))
    conf   = base * 0.7 + speed * 0.3

    from pipeline.verifier import SessionResult
    return SessionResult(
        passed=passed,
        challenges_passed=done,
        challenges_total=total,
        total_blinks=blink_det.total_blinks,
        elapsed_s=round(elapsed, 2),
        confidence_score=round(conf, 3),
        failure_reason="" if passed else "simulation",
    )
