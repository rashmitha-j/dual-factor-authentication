

from __future__ import annotations

import os
import time
from dataclasses import dataclass
from enum import Enum, auto
from typing import Union

import cv2
import numpy as np

from cnn.model import EyeStateCNN, OPEN
from pipeline.landmark_detector import FaceLandmarkDetector
from pipeline.blink_detector import BlinkDetector, BlinkFrame
from challenge.engine import ChallengeEngine, ChallengeEvaluator
from utils.overlay import (
    draw_eye_crops, draw_ear_gauge, draw_cnn_panel,
    draw_challenge_panel, draw_face_landmarks,
    draw_status_badge, draw_no_face,
)


# ── Session result ────────────────────────────────────────────────────

@dataclass
class SessionResult:
    passed:            bool
    challenges_passed: int
    challenges_total:  int
    total_blinks:      int
    elapsed_s:         float
    confidence_score:  float
    failure_reason:    str = ""

    def __str__(self):
        s = "PASS" if self.passed else "FAIL"
        return (f"SessionResult({s}  "
                f"{self.challenges_passed}/{self.challenges_total} challenges  "
                f"{self.total_blinks} blinks  "
                f"{self.elapsed_s:.1f}s  "
                f"conf={self.confidence_score:.2f})")


class _State(Enum):
    WAITING_FOR_FACE = auto()
    CHALLENGE_ACTIVE = auto()
    PASS             = auto()
    FAIL             = auto()


# ── Verifier ─────────────────────────────────────────────────────────

class LivenessVerifier:
    """
    Parameters
    ----------
    model_path       : path to trained eye_cnn.pkl
    num_challenges   : challenges per session (default 3)
    challenge_timeout: seconds per challenge (default 15)
    display          : show OpenCV window (default True)
    eye_size         : CNN input size, must match training (default 24)
    """

    def __init__(self,
                 model_path:        str   = "models/eye_cnn.pkl",
                 num_challenges:    int   = 3,
                 challenge_timeout: int   = 15,
                 display:           bool  = True,
                 eye_size:          int   = 24):
        self.num_challenges    = num_challenges
        self.challenge_timeout = challenge_timeout
        self.display           = display

        # ── Load CNN model ────────────────────────────────────────────
        self.model = EyeStateCNN(input_size=eye_size)
        if os.path.isfile(model_path):
            self.model.load(model_path)
        else:
            print(f"  [Warning] Model not found at {model_path}")
            print(f"  Run: python train.py --synthetic")
            print(f"  Using untrained model (random predictions).")

        # ── Subsystems ────────────────────────────────────────────────
        self.face_detector = FaceLandmarkDetector(eye_size=eye_size)
        self.blink_detector = BlinkDetector(self.model)
        self.challenge_engine = ChallengeEngine(num_challenges=num_challenges)
        self.evaluator = ChallengeEvaluator()

    # ── Public API ────────────────────────────────────────────────────

    def run(self, source: Union[int, str] = 0) -> SessionResult:
        """
        Run one verification session.
        source : 0 for webcam, or path to video file.
        """
        # Reset all state
        self.challenge_engine.reset()
        self.blink_detector.reset()

        cap = cv2.VideoCapture(source)
        if not cap.isOpened():
            return self._result(False, 0, "cannot open video source")

        if self.display:
            cv2.namedWindow("Liveness Verification", cv2.WINDOW_NORMAL)
            cv2.resizeWindow("Liveness Verification", 800, 560)

        result = self._session_loop(cap)
        cap.release()
        if self.display:
            cv2.destroyAllWindows()
        self.face_detector.close()
        return result

    # ── Session loop ──────────────────────────────────────────────────

    def _session_loop(self, cap) -> SessionResult:
        state              = _State.WAITING_FOR_FACE
        challenge          = self.challenge_engine.current
        challenge_start_t  = None
        session_start_t    = time.time()
        fps_t              = time.time()
        fps                = 0.0
        frame_count        = 0
        last_bf            = BlinkFrame()

        if challenge:
            self.evaluator.set_challenge(challenge)

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            frame = cv2.flip(frame, 1)   # mirror for natural feel
            frame_count += 1

            # FPS
            if frame_count % 15 == 0:
                fps = 15.0 / max(1e-6, time.time() - fps_t)
                fps_t = time.time()

            # ── Face detection + eye extraction ───────────────────────
            face = self.face_detector.detect(frame)

            if face is None:
                if self.display:
                    draw_no_face(frame)
            else:
                # ── CNN blink detection ───────────────────────────────
                bf       = self.blink_detector.process(face)
                last_bf  = bf

                if self.display:
                    draw_face_landmarks(frame, face.landmarks, face.backend)
                    draw_eye_crops(
                        frame,
                        face.left_eye_crop, face.right_eye_crop,
                        bf.cnn_state, bf.cnn_state,
                        bf.cnn_conf,  bf.cnn_conf,
                    )
                    draw_ear_gauge(frame, bf.ear)
                    draw_cnn_panel(frame, bf.cnn_conf, bf.cnn_state, bf.ear, fps)

                # ── State transitions ─────────────────────────────────
                if state == _State.WAITING_FOR_FACE:
                    state             = _State.CHALLENGE_ACTIVE
                    challenge_start_t = time.time()

                elif state == _State.CHALLENGE_ACTIVE:
                    time_left = self.challenge_timeout - (time.time() - challenge_start_t)

                    if self.display and challenge:
                        done, total = self.challenge_engine.progress
                        draw_challenge_panel(
                            frame, challenge,
                            self.evaluator.progress_label,
                            done, total, time_left,
                            self.challenge_timeout,
                        )

                    # Timeout?
                    if time_left <= 0:
                        state = _State.FAIL
                        break

                    # Evaluate current challenge
                    if self.evaluator.evaluate(bf):
                        next_ch = self.challenge_engine.advance()
                        if self.challenge_engine.is_complete:
                            state = _State.PASS
                            if self.display:
                                draw_status_badge(frame, "VERIFIED  ✓", (0, 215, 90))
                                cv2.imshow("Liveness Verification", frame)
                                cv2.waitKey(2000)
                            break
                        else:
                            challenge             = next_ch
                            challenge_start_t     = time.time()
                            self.evaluator.set_challenge(challenge)

            # Waiting overlay
            if state == _State.WAITING_FOR_FACE and self.display:
                H, W = frame.shape[:2]
                cv2.putText(frame, "Position your face in the frame",
                            (W//2 - 160, H - 25), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, (180, 180, 180), 1, cv2.LINE_AA)

            if self.display:
                cv2.imshow("Liveness Verification", frame)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord('q'), 27):
                    return self._result(False, 0, "cancelled by user")

        # Show fail badge
        if state == _State.FAIL and self.display:
            ret2, frame2 = cap.read()
            if ret2:
                frame2 = cv2.flip(frame2, 1)
            else:
                frame2 = np.zeros((480, 640, 3), np.uint8)
            draw_status_badge(frame2, "FAILED  ✗", (60, 60, 220))
            cv2.imshow("Liveness Verification", frame2)
            cv2.waitKey(2000)

        elapsed = time.time() - session_start_t
        passed  = (state == _State.PASS)
        return self._result(passed, elapsed,
                            "" if passed else "timeout or incomplete")

    # ── Build result ──────────────────────────────────────────────────

    def _result(self, passed: bool, elapsed: float, reason: str) -> SessionResult:
        done, total = self.challenge_engine.progress
        base   = done / max(1, total)
        speed  = max(0.0, 1.0 - elapsed / (total * self.challenge_timeout + 1e-6))
        blinks = self.blink_detector.total_blinks
        blink_ratio = min(1.0, blinks / max(1, done))
        confidence  = base * 0.6 + speed * 0.2 + blink_ratio * 0.2
        return SessionResult(
            passed=passed,
            challenges_passed=done,
            challenges_total=total,
            total_blinks=blinks,
            elapsed_s=round(elapsed, 2),
            confidence_score=round(confidence, 3),
            failure_reason=reason,
        )
