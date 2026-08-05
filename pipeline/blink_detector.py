

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from cnn.model import EyeStateCNN, CLOSED, OPEN
from pipeline.landmark_detector import FaceResult

# ── Blink detection parameters ────────────────────────────────────────
CNN_MIN_CONF      = 0.65   # minimum CNN confidence to trust prediction
EAR_CLOSED_THRESH = 0.21   # fallback geometric threshold
CONSEC_FRAMES     = 2      # frames CNN must say "closed" to confirm blink
COOLDOWN_FRAMES   = 5      # min frames between registered blinks
SLOW_BLINK_MIN_MS = 250.0  # ms — minimum closed duration for "slow blink"
SLOW_BLINK_MAX_MS = 1800.0 # ms — above this = intentional hold, not blink
GAZE_HOLD_FRAMES  = 14     # frames iris must stay in direction to register
GAZE_THRESHOLD    = 0.30   # normalised iris offset from centre
WIDE_HOLD_FRAMES  = 22     # frames eyes must stay wide-open
WIDE_EAR_THRESH   = 0.34   # EAR above this = wide open


# ── Per-frame result ──────────────────────────────────────────────────

@dataclass
class BlinkFrame:
    """Output from BlinkDetector.process() for one frame."""
    cnn_state:         int   = OPEN   # CNN prediction: OPEN or CLOSED
    cnn_conf:          float = 1.0    # CNN confidence
    ear:               float = 0.30   # geometric EAR (mean both eyes)
    eye_closed:        bool  = False  # confirmed closed (CONSEC_FRAMES)
    blink_detected:    bool  = False  # rising-edge blink event
    closed_duration_ms: float = 0.0  # how long eye was closed (on open)
    gaze_left:         bool  = False
    gaze_right:        bool  = False
    timestamp_ms:      float = 0.0
    total_blinks:      int   = 0


# ── Blink Detector ────────────────────────────────────────────────────

class BlinkDetector:
    """
    Stateful per-session blink detector.
    Call process(face_result) each frame.

    Parameters
    ----------
    model : EyeStateCNN  (must already be loaded)
    """

    def __init__(self, model: EyeStateCNN):
        self.model = model
        self._reset()

    def _reset(self):
        self._consec_closed:   int   = 0
        self._cooldown:        int   = 0
        self._eye_was_closed:  bool  = False
        self._close_start_ms:  float = 0.0
        self._gaze_left_cnt:   int   = 0
        self._gaze_right_cnt:  int   = 0
        self._wide_open_cnt:   int   = 0
        self.total_blinks:     int   = 0
        self.blink_timestamps: List[float] = []

    def reset(self):
        self._reset()

    def process(self, face: FaceResult) -> BlinkFrame:
        """
        Process one frame.

        Parameters
        ----------
        face : FaceResult from FaceLandmarkDetector.detect()

        Returns
        -------
        BlinkFrame with all per-frame metrics
        """
        now_ms = time.time() * 1000.0

        # ── CNN prediction (both eyes) ────────────────────────────────
        left_pred,  left_conf  = self.model.predict(face.left_eye_crop)
        right_pred, right_conf = self.model.predict(face.right_eye_crop)

        # Average CNN state (both eyes must agree for high confidence)
        avg_conf = (left_conf + right_conf) / 2.0

        # Primary signal: CNN
        if left_pred == CLOSED and right_pred == CLOSED:
            cnn_state = CLOSED
            cnn_conf  = avg_conf
        elif left_pred == OPEN and right_pred == OPEN:
            cnn_state = OPEN
            cnn_conf  = avg_conf
        else:
            # Disagreement → use geometric EAR as tiebreaker
            ear_closed = face.mean_ear < EAR_CLOSED_THRESH
            cnn_state  = CLOSED if ear_closed else OPEN
            cnn_conf   = 0.55   # low confidence signal

        # ── Merge CNN + EAR ───────────────────────────────────────────
        ear        = face.mean_ear
        ear_closed = ear < EAR_CLOSED_THRESH

        # Low-confidence CNN → fall back to EAR
        if cnn_conf < CNN_MIN_CONF:
            eye_signal_closed = ear_closed
        else:
            # Both must agree for "definitely closed"
            eye_signal_closed = (cnn_state == CLOSED) and ear_closed

        # ── Consecutive-frame filter ──────────────────────────────────
        if eye_signal_closed:
            self._consec_closed += 1
        else:
            self._consec_closed = 0

        confirmed_closed = self._consec_closed >= CONSEC_FRAMES

        # ── Cooldown ──────────────────────────────────────────────────
        if self._cooldown > 0:
            self._cooldown -= 1

        # ── Blink edge detection ──────────────────────────────────────
        blink_detected    = False
        closed_duration_ms = 0.0

        if confirmed_closed and not self._eye_was_closed:
            # Falling edge (eye just closed)
            self._eye_was_closed = True
            self._close_start_ms = now_ms

        elif not eye_signal_closed and self._eye_was_closed:
            # Rising edge (eye just opened)
            self._eye_was_closed   = False
            closed_duration_ms     = now_ms - self._close_start_ms
            if self._cooldown == 0:
                blink_detected         = True
                self.total_blinks     += 1
                self.blink_timestamps.append(now_ms)
                self._cooldown         = COOLDOWN_FRAMES

        # ── Gaze ─────────────────────────────────────────────────────
        avg_iris_x = (face.left_iris_x + face.right_iris_x) / 2.0
        offset     = avg_iris_x - 0.5

        if offset < -GAZE_THRESHOLD:
            self._gaze_left_cnt  += 1
            self._gaze_right_cnt  = 0
        elif offset > GAZE_THRESHOLD:
            self._gaze_right_cnt += 1
            self._gaze_left_cnt   = 0
        else:
            self._gaze_left_cnt  = max(0, self._gaze_left_cnt  - 1)
            self._gaze_right_cnt = max(0, self._gaze_right_cnt - 1)

        gaze_left  = self._gaze_left_cnt  >= GAZE_HOLD_FRAMES
        gaze_right = self._gaze_right_cnt >= GAZE_HOLD_FRAMES

        # ── Wide-open hold ────────────────────────────────────────────
        if ear > WIDE_EAR_THRESH and cnn_state == OPEN:
            self._wide_open_cnt += 1
        else:
            self._wide_open_cnt = 0

        return BlinkFrame(
            cnn_state=cnn_state,
            cnn_conf=round(cnn_conf, 3),
            ear=round(ear, 4),
            eye_closed=confirmed_closed,
            blink_detected=blink_detected,
            closed_duration_ms=round(closed_duration_ms, 1),
            gaze_left=gaze_left,
            gaze_right=gaze_right,
            timestamp_ms=now_ms,
            total_blinks=self.total_blinks,
        )

    @property
    def wide_open_count(self) -> int:
        return self._wide_open_cnt

    @property
    def current_closed_ms(self) -> float:
        if self._eye_was_closed and self._close_start_ms > 0:
            return time.time() * 1000.0 - self._close_start_ms
        return 0.0
