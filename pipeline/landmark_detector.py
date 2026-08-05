

from __future__ import annotations

import os
import urllib.request
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

# ── MediaPipe FaceLandmarker constants ───────────────────────────────

# Eye contour landmark indices (MediaPipe 478-pt model)
_LEFT_EYE_IDX  = [33, 7, 163, 144, 145, 153, 154, 155, 133,
                   173, 157, 158, 159, 160, 161, 246]
_RIGHT_EYE_IDX = [362, 382, 381, 380, 374, 373, 390, 249, 263,
                   466, 388, 387, 386, 385, 384, 398]

# Iris centre landmarks (refined 478-pt model)
_LEFT_IRIS_CTR  = 468
_RIGHT_IRIS_CTR = 473

# EAR vertical/horizontal pairs (subset of contour)
_LEFT_EAR_IDX  = [33, 160, 158, 133, 153, 144]
_RIGHT_EAR_IDX = [362, 385, 387, 263, 373, 380]

MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
    "face_landmarker/float16/latest/face_landmarker.task"
)
MODEL_DEFAULT_PATH = os.path.join("models", "face_landmarker.task")


# ── Result dataclass ─────────────────────────────────────────────────

@dataclass
class FaceResult:
    """Per-frame detection output."""
    left_eye_crop:  np.ndarray   # (1, H, W) float32 [0,1]
    right_eye_crop: np.ndarray   # (1, H, W) float32 [0,1]
    left_ear:       float        # Eye Aspect Ratio
    right_ear:      float        # Eye Aspect Ratio
    left_iris_x:    float        # normalised iris x in [0,1]
    right_iris_x:   float        # normalised iris x in [0,1]
    landmarks:      Optional[object] = None  # raw landmark list
    backend:        str = "mediapipe"

    @property
    def mean_ear(self) -> float:
        return (self.left_ear + self.right_ear) / 2.0


# ── Eye Aspect Ratio helper ──────────────────────────────────────────

def _ear_from_points(pts: np.ndarray) -> float:
    """pts : (6, 2) array in pixel coords."""
    from scipy.spatial.distance import euclidean
    A = euclidean(pts[1], pts[5])
    B = euclidean(pts[2], pts[4])
    C = euclidean(pts[0], pts[3])
    return (A + B) / (2.0 * C + 1e-6)


# ── Eye crop extractor ───────────────────────────────────────────────

def _crop_eye(frame: np.ndarray, lm_pts: np.ndarray,
              pad: float = 0.30, size: int = 24) -> np.ndarray:
    """
    Crop the eye region from the frame using its landmark bounding box.

    Parameters
    ----------
    frame   : (H, W, 3) BGR frame
    lm_pts  : (N, 2) pixel-coord landmarks around the eye
    pad     : fractional padding around the bounding box
    size    : output side length (default 24 = MRL size)

    Returns
    -------
    (1, size, size) float32 normalised [0, 1] grayscale
    """
    x_min, y_min = lm_pts.min(axis=0)
    x_max, y_max = lm_pts.max(axis=0)
    w, h = x_max - x_min, y_max - y_min

    # Add padding
    x_min = int(max(0, x_min - w * pad))
    y_min = int(max(0, y_min - h * pad))
    x_max = int(min(frame.shape[1], x_max + w * pad))
    y_max = int(min(frame.shape[0], y_max + h * pad))

    if x_max <= x_min or y_max <= y_min:
        return np.zeros((1, size, size), dtype=np.float32)

    crop = frame[y_min:y_max, x_min:x_max]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    # CLAHE for contrast normalisation (handles different lighting)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(4, 4))
    gray  = clahe.apply(gray)
    resized = cv2.resize(gray, (size, size), interpolation=cv2.INTER_AREA)
    return (resized.astype(np.float32) / 255.0)[np.newaxis]  # (1,H,W)


# ── Main detector class ───────────────────────────────────────────────

class FaceLandmarkDetector:
    """
    Unified face landmark detector.
    Primary backend: MediaPipe FaceLandmarker (Tasks API)
    Fallback:        OpenCV Haar cascade

    Parameters
    ----------
    model_path  : path to face_landmarker.task (auto-downloaded if missing)
    eye_size    : CNN input size (default 24)
    eye_pad     : fractional padding around eye box (default 0.3)
    auto_download : attempt model download if not found
    """

    def __init__(self,
                 model_path:      str   = MODEL_DEFAULT_PATH,
                 eye_size:        int   = 24,
                 eye_pad:         float = 0.30,
                 auto_download:   bool  = True):
        self.eye_size   = eye_size
        self.eye_pad    = eye_pad
        self.backend    = "none"
        self._mp_lm     = None
        self._haar_face = None
        self._haar_leye = None
        self._haar_reye = None

        self._init(model_path, auto_download)

    # ── Initialisation ────────────────────────────────────────────────

    def _init(self, model_path: str, auto_download: bool):
        if self._try_mediapipe(model_path, auto_download):
            return
        print("  [Detector] MediaPipe unavailable — using OpenCV Haar fallback")
        self._init_haar()

    def _try_mediapipe(self, model_path: str, auto_download: bool) -> bool:
        try:
            from mediapipe.tasks import python as mp_python
            from mediapipe.tasks.python import vision as mp_vision

            if not os.path.isfile(model_path):
                if auto_download:
                    print(f"  [Detector] Downloading face_landmarker.task (~1.8 MB)…")
                    os.makedirs(os.path.dirname(model_path) or ".", exist_ok=True)
                    try:
                        urllib.request.urlretrieve(MODEL_URL, model_path)
                        print(f"  [Detector] Model downloaded → {model_path}")
                    except Exception as e:
                        print(f"  [Detector] Download failed: {e}")
                        return False
                else:
                    return False

            base_opts = mp_python.BaseOptions(model_asset_path=model_path)
            opts = mp_vision.FaceLandmarkerOptions(
                base_options=base_opts,
                output_face_blendshapes=False,
                output_facial_transformation_matrixes=False,
                num_faces=1,
                min_face_detection_confidence=0.6,
                min_face_presence_confidence=0.6,
                min_tracking_confidence=0.5,
            )
            self._mp_lm  = mp_vision.FaceLandmarker.create_from_options(opts)
            self.backend = "mediapipe"
            print("  [Detector] Backend: MediaPipe FaceLandmarker (478 landmarks)")
            return True

        except Exception as e:
            print(f"  [Detector] MediaPipe init failed: {e}")
            return False

    def _init_haar(self):
        data = cv2.data.haarcascades
        self._haar_face = cv2.CascadeClassifier(
            os.path.join(data, "haarcascade_frontalface_default.xml"))
        self._haar_leye = cv2.CascadeClassifier(
            os.path.join(data, "haarcascade_lefteye_2splits.xml"))
        self._haar_reye = cv2.CascadeClassifier(
            os.path.join(data, "haarcascade_righteye_2splits.xml"))
        self.backend = "opencv_haar"
        print("  [Detector] Backend: OpenCV Haar cascade")

    # ── Public API ────────────────────────────────────────────────────

    def detect(self, frame: np.ndarray) -> Optional[FaceResult]:
        """
        Detect face and extract eye crops from one BGR frame.
        Returns None if no face found.
        """
        if self.backend == "mediapipe":
            return self._detect_mediapipe(frame)
        else:
            return self._detect_haar(frame)

    # ── MediaPipe path ────────────────────────────────────────────────

    def _detect_mediapipe(self, frame: np.ndarray) -> Optional[FaceResult]:
        import mediapipe as mp
        from mediapipe.tasks.python import vision as mp_vision

        rgb  = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result = self._mp_lm.detect(mp_img)

        if not result.face_landmarks:
            return None

        lm   = result.face_landmarks[0]
        H, W = frame.shape[:2]

        # Convert normalised coords → pixels
        def px(idx): return np.array([lm[idx].x * W, lm[idx].y * H])

        # Eye contour pixel arrays
        left_pts  = np.array([px(i) for i in _LEFT_EYE_IDX])
        right_pts = np.array([px(i) for i in _RIGHT_EYE_IDX])

        # EAR landmarks
        left_ear_pts  = np.array([px(i) for i in _LEFT_EAR_IDX])
        right_ear_pts = np.array([px(i) for i in _RIGHT_EAR_IDX])
        left_ear  = _ear_from_points(left_ear_pts)
        right_ear = _ear_from_points(right_ear_pts)

        # Iris x offset (gaze proxy)
        def iris_x(ctr_idx, outer_idx, inner_idx):
            cx = px(ctr_idx)[0]
            ox = px(outer_idx)[0]
            ix = px(inner_idx)[0]
            span = abs(ix - ox)
            return float(np.clip((cx - min(ox,ix)) / (span + 1e-6), 0, 1))

        l_iris_x = iris_x(_LEFT_IRIS_CTR,  33,  133)
        r_iris_x = iris_x(_RIGHT_IRIS_CTR, 362, 263)

        # Crop eye regions
        left_crop  = _crop_eye(frame, left_pts,  self.eye_pad, self.eye_size)
        right_crop = _crop_eye(frame, right_pts, self.eye_pad, self.eye_size)

        return FaceResult(
            left_eye_crop=left_crop,
            right_eye_crop=right_crop,
            left_ear=left_ear,
            right_ear=right_ear,
            left_iris_x=l_iris_x,
            right_iris_x=r_iris_x,
            landmarks=lm,
            backend="mediapipe",
        )

    # ── OpenCV Haar fallback ──────────────────────────────────────────

    def _detect_haar(self, frame: np.ndarray) -> Optional[FaceResult]:
        gray  = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        faces = self._haar_face.detectMultiScale(
            gray, 1.1, 5, minSize=(80, 80))
        if len(faces) == 0:
            return None

        fx, fy, fw, fh = max(faces, key=lambda r: r[2]*r[3])
        face_gray = gray[fy:fy+fh, fx:fx+fw]
        fH, fW    = face_gray.shape

        def _best_eye(cascade, side):
            eyes = cascade.detectMultiScale(face_gray, 1.1, 3, minSize=(15,15))
            eyes_upper = [e for e in eyes if e[1] < fH * 0.55]
            if len(eyes_upper) == 0:
                return None
            exp_x = fW * 0.25 if side == "left" else fW * 0.65
            return min(eyes_upper, key=lambda e: abs(e[0]+e[2]/2 - exp_x))

        le = _best_eye(self._haar_leye, "left")
        re = _best_eye(self._haar_reye, "right")

        def _haar_crop(eye_rect):
            if eye_rect is None:
                return np.zeros((1, self.eye_size, self.eye_size), np.float32)
            ex, ey, ew, eh = eye_rect
            # Absolute frame coords
            ax = fx + ex; ay = fy + ey
            pad_x = int(ew * 0.3); pad_y = int(eh * 0.3)
            x1 = max(0, ax - pad_x); y1 = max(0, ay - pad_y)
            x2 = min(frame.shape[1], ax+ew+pad_x)
            y2 = min(frame.shape[0], ay+eh+pad_y)
            crop = frame[y1:y2, x1:x2]
            if crop.size == 0:
                return np.zeros((1, self.eye_size, self.eye_size), np.float32)
            g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            g = cv2.resize(g, (self.eye_size, self.eye_size))
            return (g.astype(np.float32)/255.0)[np.newaxis]

        def _haar_ear(eye_rect):
            if eye_rect is None: return 0.30
            _, _, ew, eh = eye_rect
            # Approximate EAR from aspect ratio of eye box
            return float(np.clip(eh / (ew + 1e-6) * 1.5, 0.1, 0.5))

        return FaceResult(
            left_eye_crop=_haar_crop(le),
            right_eye_crop=_haar_crop(re),
            left_ear=_haar_ear(le),
            right_ear=_haar_ear(re),
            left_iris_x=0.5,
            right_iris_x=0.5,
            landmarks=None,
            backend="opencv_haar",
        )

    def close(self):
        if self._mp_lm is not None:
            try: self._mp_lm.close()
            except: pass
