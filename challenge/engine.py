
from __future__ import annotations

import random
from dataclasses import dataclass
from enum import Enum, auto
from typing import List, Optional

from pipeline.blink_detector import (
    BlinkFrame, SLOW_BLINK_MIN_MS, SLOW_BLINK_MAX_MS,
    GAZE_HOLD_FRAMES, WIDE_HOLD_FRAMES, WIDE_EAR_THRESH
)


class ChallengeType(Enum):
    BLINK_ONCE   = auto()
    BLINK_TWICE  = auto()
    BLINK_THRICE = auto()
    SLOW_BLINK   = auto()
    LOOK_LEFT    = auto()
    LOOK_RIGHT   = auto()
    OPEN_WIDE    = auto()


@dataclass
class Challenge:
    ctype:          ChallengeType
    display_text:   str
    hint_text:      str
    required_blinks: int = 0
    gaze_direction: Optional[str] = None

    def __str__(self):
        return f"Challenge({self.ctype.name})"


_CATALOGUE: List[Challenge] = [
    Challenge(ChallengeType.BLINK_ONCE,   "Blink once",      "Natural single blink",         required_blinks=1),
    Challenge(ChallengeType.BLINK_TWICE,  "Blink twice",     "Two complete blinks",          required_blinks=2),
    Challenge(ChallengeType.BLINK_THRICE, "Blink 3 times",   "Three blinks in a row",        required_blinks=3),
    Challenge(ChallengeType.SLOW_BLINK,   "Blink slowly",    "Hold closed for ~0.5 seconds"),
   # Challenge(ChallengeType.LOOK_LEFT,    "Look LEFT  ←",    "Turn gaze to your left",       gaze_direction="left"),
   # Challenge(ChallengeType.LOOK_RIGHT,   "Look RIGHT →",    "Turn gaze to your right",      gaze_direction="right"),
    Challenge(ChallengeType.OPEN_WIDE,    "Open eyes WIDE",  "Hold wide open for ~1 second"),
]
_BY_TYPE = {c.ctype: c for c in _CATALOGUE}


class ChallengeEngine:
    """Generates a randomised non-repeating challenge sequence each session."""

    def __init__(self, num_challenges: int = 3, seed: Optional[int] = None):
        self.num_challenges = min(num_challenges, len(_CATALOGUE))
        self._rng = random.Random(seed)
        self._sequence: List[Challenge] = []
        self._idx: int = 0
        self._generate()

    def _generate(self):
        pool = list(_CATALOGUE)
        self._rng.shuffle(pool)
        self._sequence = pool[:self.num_challenges]
        self._idx = 0

    def reset(self, seed: Optional[int] = None):
        if seed is not None:
            self._rng.seed(seed)
        self._generate()

    @property
    def current(self) -> Optional[Challenge]:
        return self._sequence[self._idx] if self._idx < len(self._sequence) else None

    @property
    def is_complete(self) -> bool:
        return self._idx >= len(self._sequence)

    @property
    def progress(self):
        return self._idx, len(self._sequence)

    def advance(self):
        self._idx += 1
        return self.current

    @property
    def sequence_summary(self) -> str:
        return " → ".join(c.ctype.name for c in self._sequence)


class ChallengeEvaluator:
    """
    Per-frame evaluator: maps BlinkFrame events → challenge pass/fail.
    """

    def __init__(self):
        self._challenge: Optional[Challenge] = None
        self._blink_count    = 0
        self._gaze_frames    = 0
        self._wide_frames    = 0

    def set_challenge(self, ch: Challenge):
        self._challenge   = ch
        self._blink_count = 0
        self._gaze_frames = 0
        self._wide_frames = 0

    def evaluate(self, bf: BlinkFrame) -> bool:
        """Returns True when the current challenge is satisfied."""
        if self._challenge is None:
            return False
        ct = self._challenge.ctype

        if ct in (ChallengeType.BLINK_ONCE,
                  ChallengeType.BLINK_TWICE,
                  ChallengeType.BLINK_THRICE):
            if bf.blink_detected:
                self._blink_count += 1
            return self._blink_count >= self._challenge.required_blinks

        if ct == ChallengeType.SLOW_BLINK:
            if bf.blink_detected:
                d = bf.closed_duration_ms
                return SLOW_BLINK_MIN_MS <= d <= SLOW_BLINK_MAX_MS
            return False

        if ct == ChallengeType.LOOK_LEFT:
            if bf.gaze_left:
                self._gaze_frames += 1
            else:
                self._gaze_frames = 0
            return self._gaze_frames >= GAZE_HOLD_FRAMES

        if ct == ChallengeType.LOOK_RIGHT:
            if bf.gaze_right:
                self._gaze_frames += 1
            else:
                self._gaze_frames = 0
            return self._gaze_frames >= GAZE_HOLD_FRAMES

        if ct == ChallengeType.OPEN_WIDE:
            if bf.ear > WIDE_EAR_THRESH:
                self._wide_frames += 1
            else:
                self._wide_frames = 0
            return self._wide_frames >= WIDE_HOLD_FRAMES

        return False

    @property
    def progress_label(self) -> str:
        if self._challenge is None:
            return ""
        ct = self._challenge.ctype
        if ct in (ChallengeType.BLINK_ONCE, ChallengeType.BLINK_TWICE,
                  ChallengeType.BLINK_THRICE):
            return f"{self._blink_count}/{self._challenge.required_blinks} blinks"
        if ct == ChallengeType.SLOW_BLINK:
            return "waiting for slow blink…"
        if ct in (ChallengeType.LOOK_LEFT, ChallengeType.LOOK_RIGHT):
            return f"{self._gaze_frames}/{GAZE_HOLD_FRAMES} frames held"
        if ct == ChallengeType.OPEN_WIDE:
            return f"{self._wide_frames}/{WIDE_HOLD_FRAMES} frames held"
        return ""
