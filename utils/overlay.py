

from __future__ import annotations

import cv2
import numpy as np

from cnn.model import CLOSED, OPEN

_FONT  = cv2.FONT_HERSHEY_SIMPLEX
_MONO  = cv2.FONT_HERSHEY_PLAIN
_GREEN = (0, 215, 90)
_RED   = (60, 60, 220)
_AMBER = (0, 185, 220)
_GRAY  = (160, 160, 160)
_WHITE = (230, 230, 230)
_BLACK = (0, 0, 0)
_CYAN  = (200, 190, 0)

_ALPHA = 0.55


def _panel(frame, x, y, w, h, alpha=_ALPHA):
    ov = frame.copy()
    cv2.rectangle(ov, (x, y), (x+w, y+h), _BLACK, -1)
    cv2.addWeighted(ov, alpha, frame, 1-alpha, 0, frame)


def _text(frame, text, x, y, color=_WHITE, scale=0.50, thick=1):
    cv2.putText(frame, text, (x, y), _FONT, scale, color, thick, cv2.LINE_AA)


# ── Eye crops (top-left corner) ─────────────────────────────────────

def draw_eye_crops(frame, left_crop, right_crop,
                   left_state, right_state,
                   left_conf, right_conf,
                   size=72):
    """Display left and right eye crop side by side with CNN label."""
    H, W = frame.shape[:2]
    margin = 8

    for i, (crop, state, conf) in enumerate(
            [(left_crop, left_state, left_conf),
             (right_crop, right_state, right_conf)]):

        x0 = margin + i * (size + margin + 60)
        y0 = margin

        # Upscale crop
        img = (crop[0] * 255).astype(np.uint8)
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
        img_bgr = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

        # Border colour: green=open, red=closed
        border_color = _GREEN if state == OPEN else _RED
        cv2.rectangle(img_bgr, (0,0), (size-1,size-1), border_color, 2)

        frame[y0:y0+size, x0:x0+size] = img_bgr

        # Label + conf bar
        label = "OPEN" if state == OPEN else "CLOSED"
        color = _GREEN if state == OPEN else _RED
        _text(frame, label, x0, y0 + size + 14, color, 0.40)
        # Confidence bar
        bar_w = size
        fill  = int(bar_w * conf)
        cv2.rectangle(frame, (x0, y0+size+18), (x0+bar_w, y0+size+24), (50,50,50), -1)
        cv2.rectangle(frame, (x0, y0+size+18), (x0+fill, y0+size+24), color, -1)
        _text(frame, f"{conf*100:.0f}%", x0+bar_w+4, y0+size+24, _GRAY, 0.35)

    # Labels
    name_y = margin + size + 30
    _text(frame, "Left eye", margin + 2, name_y, _GRAY, 0.35)
    _text(frame, "Right eye", margin + size + margin + 62, name_y, _GRAY, 0.35)


# ── EAR gauge (right edge) ──────────────────────────────────────────

def draw_ear_gauge(frame, ear, threshold=0.21):
    H, W = frame.shape[:2]
    gx = W - 22; gauge_h = int(H * 0.40)
    gy = (H - gauge_h) // 2

    cv2.rectangle(frame, (gx, gy), (gx+12, gy+gauge_h), (55,55,55), -1)
    fill_h = int(gauge_h * min(1.0, ear / 0.50))
    color  = _RED if ear < threshold else _GREEN
    cv2.rectangle(frame, (gx, gy+gauge_h-fill_h), (gx+12, gy+gauge_h), color, -1)

    thresh_y = gy + gauge_h - int(gauge_h * threshold / 0.50)
    cv2.line(frame, (gx-4, thresh_y), (gx+16, thresh_y), _AMBER, 1)
    _text(frame, "EAR", gx-2, gy-7, _GRAY, 0.32)
    _text(frame, f"{ear:.2f}", gx-6, gy+gauge_h+14, _GRAY, 0.32)


# ── CNN confidence panel (bottom-left) ──────────────────────────────

def draw_cnn_panel(frame, cnn_conf, cnn_state, ear, fps):
    H, W  = frame.shape[:2]
    pw, ph = 210, 72
    _panel(frame, 0, H-ph, pw, ph)
    state_str = "OPEN  " if cnn_state == OPEN else "CLOSED"
    col       = _GREEN if cnn_state == OPEN else _RED
    _text(frame, f"CNN : {state_str}  {cnn_conf*100:.1f}%", 8, H-ph+18, col,    0.45)
    _text(frame, f"EAR : {ear:.3f}",                         8, H-ph+36, _AMBER, 0.45)
    _text(frame, f"FPS : {fps:.1f}",                         8, H-ph+54, _GRAY,  0.40)


# ── Challenge panel (top-centre) ────────────────────────────────────

def draw_challenge_panel(frame, challenge, progress_label,
                          done, total, time_left, timeout):
    H, W   = frame.shape[:2]
    pw     = min(W, 540); px = (W - pw) // 2
    _panel(frame, px, 0, pw, 110, alpha=0.65)

    # Challenge text
    cv2.putText(frame, challenge.display_text,
                (px+14, 34), _FONT, 0.72, _WHITE, 2, cv2.LINE_AA)
    # Hint
    _text(frame, challenge.hint_text,   px+14, 56, _GRAY,  0.42)
    # Progress label (CNN / blink count)
    _text(frame, progress_label,        px+14, 76, _AMBER, 0.42)

    # Progress dots
    dot_x = px + pw - 20 - total * 18
    for i in range(total):
        c = _GREEN if i < done else (_AMBER if i == done else _GRAY)
        cv2.circle(frame, (dot_x + i*18, 20), 6, c, -1)

    # Timer bar
    bx = px + 14; bw = pw - 28; by = 92
    cv2.rectangle(frame, (bx, by), (bx+bw, by+8), (60,60,60), -1)
    frac  = max(0.0, time_left / timeout)
    fill  = int(bw * frac)
    bcol  = _GREEN if frac > 0.4 else _AMBER if frac > 0.15 else _RED
    cv2.rectangle(frame, (bx, by), (bx+fill, by+8), bcol, -1)
    _text(frame, f"{max(0,time_left):.1f}s", bx+bw+6, by+8, _GRAY, 0.38)


# ── Face-box + landmark dots ─────────────────────────────────────────

def draw_face_landmarks(frame, landmarks, backend):
    if backend != "mediapipe" or landmarks is None:
        return
    H, W = frame.shape[:2]
    # Draw a subset of key landmarks (eyes + brows)
    EYE_IDXS = [33,133,362,263,159,145,386,374,
                 7,163,144,153,154,155,157,158,160,161,
                 382,381,380,374,373,390,249,466,387,385,384]
    for i in EYE_IDXS:
        lm = landmarks[i]
        px = int(lm.x * W); py = int(lm.y * H)
        cv2.circle(frame, (px, py), 1, (0, 180, 80), -1)


# ── Status badge (pass / fail) ───────────────────────────────────────

def draw_status_badge(frame, text, color=_GREEN):
    H, W = frame.shape[:2]
    _panel(frame, 0, H//2-50, W, 100, alpha=0.72)
    sz = cv2.getTextSize(text, _FONT, 1.3, 2)[0]
    x  = (W - sz[0]) // 2
    cv2.putText(frame, text, (x, H//2+14), _FONT, 1.3, color, 2, cv2.LINE_AA)


# ── No-face overlay ──────────────────────────────────────────────────

def draw_no_face(frame):
    H, W = frame.shape[:2]
    _text(frame, "No face detected — look at the camera",
          12, H-14, _RED, 0.48)
