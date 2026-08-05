

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np


@dataclass
class PreprocessConfig:
    """All preprocessor settings in one place."""
    target_size:     int   = 24       # output spatial dimension
    clahe_clip:      float = 2.0      # CLAHE clip limit
    clahe_grid:      Tuple = (4, 4)   # CLAHE tile grid size
    denoise:         bool  = False    # apply Gaussian blur σ=0.5
    denoise_sigma:   float = 0.5
    min_crop_pixels: int   = 8        # reject crops smaller than this


class EyePreprocessor:
    """
    Callable preprocessor: raw crop → CNN-ready tensor.

    Parameters
    ----------
    config : PreprocessConfig  (or pass keyword args directly)

    Examples
    --------
    >>> pre = EyePreprocessor(target_size=24)
    >>> tensor = pre(bgr_crop)           # (1, 24, 24) float32
    >>> tensor = pre(gray_crop)          # same
    >>> tensor = pre(None)               # returns zero tensor (safe fallback)
    """

    def __init__(self, target_size: int = 24, **kwargs):
        cfg_kwargs = {"target_size": target_size}
        cfg_kwargs.update(kwargs)
        self.cfg   = PreprocessConfig(**cfg_kwargs)
        self._clahe = cv2.createCLAHE(
            clipLimit=self.cfg.clahe_clip,
            tileGridSize=self.cfg.clahe_grid,
        )

    # ── Callable interface ────────────────────────────────────────────

    def __call__(self, image: Optional[np.ndarray]) -> np.ndarray:
        """
        Preprocess one eye crop.

        Parameters
        ----------
        image : np.ndarray
            BGR (H,W,3), grayscale (H,W), or already (1,H,W) float32.
            Pass None to get a zero tensor (safe fallback for missing detections).

        Returns
        -------
        np.ndarray  shape (1, target_size, target_size)  dtype float32  range [0,1]
        """
        size = self.cfg.target_size

        if image is None:
            return np.zeros((1, size, size), dtype=np.float32)

        # ── Grayscale conversion ──────────────────────────────────────
        if image.ndim == 3 and image.shape[2] == 3:
            gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        elif image.ndim == 3 and image.shape[0] == 1:
            # Already (1,H,W) — check if float
            if image.dtype == np.float32:
                return image  # already processed
            gray = image[0]
        elif image.ndim == 2:
            gray = image
        else:
            return np.zeros((1, size, size), dtype=np.float32)

        # Reject tiny crops (detection failure)
        if gray.shape[0] < self.cfg.min_crop_pixels or \
           gray.shape[1] < self.cfg.min_crop_pixels:
            return np.zeros((1, size, size), dtype=np.float32)

        # ── Ensure uint8 for CLAHE ────────────────────────────────────
        if gray.dtype != np.uint8:
            gray = (np.clip(gray, 0, 1) * 255).astype(np.uint8)

        # ── CLAHE ─────────────────────────────────────────────────────
        gray = self._clahe.apply(gray)

        # ── Optional denoising ────────────────────────────────────────
        if self.cfg.denoise:
            gray = cv2.GaussianBlur(
                gray,
                (0, 0),
                self.cfg.denoise_sigma,
            )

        # ── Resize ────────────────────────────────────────────────────
        if gray.shape != (size, size):
            gray = cv2.resize(
                gray, (size, size),
                interpolation=cv2.INTER_AREA,
            )

        # ── Normalise → (1, H, W) float32 ────────────────────────────
        out = gray.astype(np.float32) / 255.0
        return out[np.newaxis]

    # ── Batch processing ──────────────────────────────────────────────

    def batch(self, images: list) -> np.ndarray:
        """
        Process a list of raw crops into a batched tensor.

        Returns
        -------
        np.ndarray  shape (N, 1, target_size, target_size)  float32
        """
        tensors = [self(img) for img in images]
        return np.stack(tensors, axis=0)

    # ── Augmented version (for training-time use) ─────────────────────

    def augment(self, image: np.ndarray,
                flip:       float = 0.5,
                rotate_deg: float = 0.0,
                brightness: float = 0.0,
                noise_std:  float = 0.0) -> np.ndarray:
        """
        Preprocess with optional augmentation (for training pipelines).
        Returns (1, H, W) float32.
        """
        tensor = self(image)
        img    = tensor[0].copy()

        if np.random.rand() < flip:
            img = np.fliplr(img)

        if abs(rotate_deg) > 0:
            angle = np.random.uniform(-rotate_deg, rotate_deg)
            h, w  = img.shape
            M     = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            img   = cv2.warpAffine(img, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        if abs(brightness) > 0:
            img = np.clip(img + np.random.uniform(-brightness, brightness), 0, 1)

        if noise_std > 0:
            img = np.clip(img + np.random.randn(*img.shape).astype(np.float32) * noise_std, 0, 1)

        return img[np.newaxis]

    # ── Repr ──────────────────────────────────────────────────────────

    def __repr__(self):
        c = self.cfg
        return (f"EyePreprocessor(size={c.target_size}, "
                f"clahe_clip={c.clahe_clip}, "
                f"denoise={c.denoise})")
