


from __future__ import annotations

import os
import random
from pathlib import Path
from typing import List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image


# ── Single sample ─────────────────────────────────────────────────────

class EyeSample:
    """One (image_path_or_array, label) pair."""
    __slots__ = ("path", "label", "_array")

    def __init__(self, path: str, label: int, array=None):
        self.path   = path
        self.label  = label   
        self._array = array   

    def load(self, size: int = 24) -> np.ndarray:
        """Return (1, size, size) float32 normalised [0, 1]."""
        if self._array is not None:
            arr = self._array[0]
            if arr.shape != (size, size):
                arr = cv2.resize(arr, (size, size), interpolation=cv2.INTER_AREA)
            return arr[np.newaxis].astype(np.float32)

        img = cv2.imread(self.path, cv2.IMREAD_GRAYSCALE)
        if img is None:
            try:
                img = np.array(Image.open(self.path).convert("L"))
            except Exception:
                return np.zeros((1, size, size), dtype=np.float32)

        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)
        return (img.astype(np.float32) / 255.0)[np.newaxis]


# ── Sub-dataset view ──────────────────────────────────────────────────

class _Split:
    """A named slice of samples (train / val / test)."""
    def __init__(self, samples: List[EyeSample], image_size: int, name: str = ""):
        self.samples    = samples
        self.image_size = image_size
        self.name       = name

    def __len__(self):         return len(self.samples)
    def __getitem__(self, i):  return self.samples[i]

    @property
    def n_open(self):   return sum(1 for s in self.samples if s.label == 1)
    @property
    def n_closed(self): return sum(1 for s in self.samples if s.label == 0)

    def summary(self) -> str:
        return (f"  {self.name or 'split':<8}: {len(self):>6} samples  "
                f"(open={self.n_open}, closed={self.n_closed})")


# ── Main dataset class ────────────────────────────────────────────────

class MRLDataset:
   

    OPEN_FOLDER_NAMES   = {"awake", "open", "opened"}
    CLOSED_FOLDER_NAMES = {"sleepy", "closed", "sleep", "drowsy"}
    SPLIT_FOLDER_NAMES  = {"train", "training", "test", "testing", "val",
                            "valid", "validation"}
    IMAGE_EXTS          = {".png", ".jpg", ".jpeg", ".pgm", ".bmp"}

    def __init__(self, root: str, image_size: int = 24,
                 max_per_class: Optional[int] = None):
        self.root       = Path(root)
        self.image_size = image_size
        self.samples:   List[EyeSample] = []
        self.train:     Optional[_Split] = None
        self.val:       Optional[_Split] = None
        self.test:      Optional[_Split] = None
        self.structure: str = "?"

        self._load(max_per_class)

    # ── Public API ────────────────────────────────────────────────────

    def split(self, val_ratio: float = 0.15,
              seed: int = 42) -> Tuple[_Split, _Split]:
        """
        Random train/val split (used when Structure B is detected,
        or when you want a custom split regardless of existing folders).
        """
        rng = random.Random(seed)
        s   = list(self.samples); rng.shuffle(s)
        n   = int(len(s) * val_ratio)
        trn = _Split(s[n:], self.image_size, "train")
        val = _Split(s[:n], self.image_size, "val")
        print(trn.summary())
        print(val.summary())
        return trn, val

    def __len__(self):        return len(self.samples)
    def __getitem__(self, i): return self.samples[i]

    @property
    def n_open(self):   return sum(1 for s in self.samples if s.label == 1)
    @property
    def n_closed(self): return sum(1 for s in self.samples if s.label == 0)

    # ── Detection & loading ───────────────────────────────────────────

    def _load(self, max_per_class: Optional[int]):
        """Detect structure and scan all images."""
        subdirs = [d for d in self.root.iterdir() if d.is_dir()]
        subnames = {d.name.lower() for d in subdirs}

        if subnames & self.SPLIT_FOLDER_NAMES:
            self._load_structure_a(max_per_class)
        else:
            self._load_structure_b(max_per_class)

        print(f"\n  MRL dataset loaded  (structure {self.structure})")
        print(f"  Root   : {self.root}")
        print(f"  Total  : {len(self.samples)} images  "
              f"(open={self.n_open}, closed={self.n_closed})")
        if self.train:
            print(self.train.summary())
        if self.val:
            print(self.val.summary())
        if self.test:
            print(self.test.summary())
        print()

    # ── Structure A: train/val/test → awake/sleepy ────────────────────

    def _load_structure_a(self, max_per_class: Optional[int]):
        """
        Load from:
            root/
                train/awake/   train/sleepy/
                val/awake/     val/sleepy/
                test/awake/    test/sleepy/
        """
        self.structure = "A"
        split_map = {}   # "train" | "val" | "test" → List[EyeSample]

        for split_dir in sorted(self.root.iterdir()):
            if not split_dir.is_dir():
                continue
            sname = split_dir.name.lower()
            if sname not in self.SPLIT_FOLDER_NAMES:
                continue

            # Normalise "validation" → "val", "training" → "train"
            canonical = ("val"   if sname in {"val", "valid", "validation"} else
                         "train" if sname in {"train", "training"} else
                         "test")

            split_samples: List[EyeSample] = []

            for cls_dir in sorted(split_dir.iterdir()):
                if not cls_dir.is_dir():
                    continue
                label = self._folder_label(cls_dir.name)
                if label is None:
                    continue
                imgs = self._scan_images(cls_dir)
                split_samples.extend(
                    EyeSample(str(p), label) for p in imgs
                )

            split_map[canonical] = split_samples
            self.samples.extend(split_samples)

        if max_per_class:
            self._balance(max_per_class)

        # Build _Split objects for train / val / test
        if "train" in split_map:
            self.train = _Split(split_map["train"], self.image_size, "train")
        if "val"   in split_map:
            self.val   = _Split(split_map["val"],   self.image_size, "val")
        if "test"  in split_map:
            self.test  = _Split(split_map["test"],  self.image_size, "test")

        # Shuffle each split independently
        rng = random.Random(42)
        for attr in ("train", "val", "test"):
            sp = getattr(self, attr)
            if sp:
                rng.shuffle(sp.samples)

    # ── Structure B: subject folders (s01/, s02/, …) ──────────────────

    def _load_structure_b(self, max_per_class: Optional[int]):
        """
        Load from:
            root/
                s01/  s02/ … sNN/
                    images named with label in field [4]
        """
        self.structure = "B"
        open_s, closed_s = [], []

        for subject_dir in sorted(self.root.iterdir()):
            if not subject_dir.is_dir():
                continue
            for img_path in sorted(subject_dir.iterdir()):
                if img_path.suffix.lower() not in self.IMAGE_EXTS:
                    continue
                label = self._filename_label(img_path.name)
                if label is None:
                    continue
                (open_s if label == 1 else closed_s).append(
                    EyeSample(str(img_path), label)
                )

        if max_per_class:
            random.shuffle(open_s); random.shuffle(closed_s)
            open_s   = open_s[:max_per_class]
            closed_s = closed_s[:max_per_class]

        self.samples = open_s + closed_s
        random.shuffle(self.samples)

    # ── Label parsing ─────────────────────────────────────────────────

    def _folder_label(self, folder_name: str) -> Optional[int]:
        """Return 1 (open/awake) or 0 (closed/sleepy) from folder name."""
        n = folder_name.lower()
        if n in self.OPEN_FOLDER_NAMES:
            return 1
        if n in self.CLOSED_FOLDER_NAMES:
            return 0
        return None

    @staticmethod
    def _filename_label(filename: str) -> Optional[int]:
        """
        Parse eye_state from MRL filename.
        Format: sXXXX_NNNNN_glasses_reflections_eye_state_gaze_x_seq.ext
        eye_state is field index 4 (0-based).
        """
        stem  = Path(filename).stem
        parts = stem.split("_")
        if len(parts) >= 5:
            try:
                return int(parts[4])   # 0 = closed, 1 = open
            except ValueError:
                pass
        # Fallback: try field [3] for older filename formats
        if len(parts) >= 4:
            try:
                val = int(parts[3])
                if val in (0, 1):
                    return val
            except ValueError:
                pass
        return None

    @staticmethod
    def _scan_images(folder: Path) -> List[Path]:
        exts = {".png", ".jpg", ".jpeg", ".pgm", ".bmp"}
        return [p for p in sorted(folder.iterdir())
                if p.suffix.lower() in exts]

    def _balance(self, max_per_class: int):
        """Cap samples per class after loading."""
        open_s   = [s for s in self.samples if s.label == 1]
        closed_s = [s for s in self.samples if s.label == 0]
        random.shuffle(open_s); random.shuffle(closed_s)
        self.samples = open_s[:max_per_class] + closed_s[:max_per_class]


# ── Augmentor ─────────────────────────────────────────────────────────

class Augmentor:
    """
    Online data augmentation for training.
    Applied per (1,H,W) float32 image.

    Augmentations:
        - Horizontal flip
        - Rotation ±15°
        - Brightness jitter ±0.15
        - Gaussian noise σ≈0.02
        - Cutout (random 4×4 block zeroed)
    """

    def __init__(self,
                 flip_p:       float = 0.50,
                 rotate_p:     float = 0.40,
                 brightness_p: float = 0.40,
                 noise_p:      float = 0.30,
                 cutout_p:     float = 0.30,
                 max_angle:    float = 15.0):
        self.flip_p       = flip_p
        self.rotate_p     = rotate_p
        self.brightness_p = brightness_p
        self.noise_p      = noise_p
        self.cutout_p     = cutout_p
        self.max_angle    = max_angle

    def __call__(self, img: np.ndarray) -> np.ndarray:
        x = img[0].copy()

        if np.random.rand() < self.flip_p:
            x = np.fliplr(x)

        if np.random.rand() < self.rotate_p:
            angle = np.random.uniform(-self.max_angle, self.max_angle)
            h, w  = x.shape
            M     = cv2.getRotationMatrix2D((w/2, h/2), angle, 1.0)
            x     = cv2.warpAffine(x, M, (w, h), borderMode=cv2.BORDER_REFLECT)

        if np.random.rand() < self.brightness_p:
            x = np.clip(x + np.random.uniform(-0.15, 0.15), 0.0, 1.0)

        if np.random.rand() < self.noise_p:
            x = np.clip(x + np.random.randn(*x.shape).astype(np.float32)*0.02,
                        0.0, 1.0)

        if np.random.rand() < self.cutout_p:
            h, w = x.shape
            cy = np.random.randint(0, h)
            cx = np.random.randint(0, w)
            x[max(0,cy-2):cy+2, max(0,cx-2):cx+2] = 0.0

        return x[np.newaxis]


# ── DataLoader ────────────────────────────────────────────────────────

class DataLoader:
    """
    Batch iterator.  Yields (X, y) where:
        X : (batch_size, 1, H, W) float32
        y : (batch_size,)         int32
    """

    def __init__(self, dataset, batch_size: int = 64,
                 shuffle: bool = True,
                 augmentor: Optional[Augmentor] = None,
                 image_size: int = 24):
        self.dataset    = dataset
        self.batch_size = batch_size
        self.shuffle    = shuffle
        self.augmentor  = augmentor
        self.image_size = image_size

    def __len__(self):
        return max(1, (len(self.dataset) + self.batch_size - 1) // self.batch_size)

    def __iter__(self):
        indices = list(range(len(self.dataset)))
        if self.shuffle:
            random.shuffle(indices)

        for start in range(0, len(indices), self.batch_size):
            batch_idx = indices[start: start + self.batch_size]
            imgs, labels = [], []
            for i in batch_idx:
                sample = self.dataset[i]
                img    = sample.load(self.image_size)
                if self.augmentor is not None:
                    img = self.augmentor(img)
                imgs.append(img)
                labels.append(sample.label)

            X = np.stack(imgs,   axis=0).astype(np.float32)
            y = np.array(labels, dtype=np.int32)
            yield X, y


# ── Synthetic dataset (for demo / no-dataset testing) ────────────────

class SyntheticDataset:
    """Wraps an in-memory sample list as a dataset object."""
    def __init__(self, samples: List[EyeSample], image_size: int = 24):
        self.samples    = samples
        self.image_size = image_size

    def split(self, val_ratio=0.15, seed=42) -> Tuple[_Split, _Split]:
        rng = random.Random(seed)
        s   = list(self.samples); rng.shuffle(s)
        n   = int(len(s) * val_ratio)
        return _Split(s[n:], self.image_size, "train"), \
               _Split(s[:n], self.image_size, "val")

    def __len__(self):        return len(self.samples)
    def __getitem__(self, i): return self.samples[i]


def make_synthetic_dataset(n_open: int = 500, n_closed: int = 500,
                            image_size: int = 24,
                            save_dir: Optional[str] = None) -> List[EyeSample]:
    """Generate synthetic eye images (open + closed) for demo training."""
    import cv2 as _cv2
    samples: List[EyeSample] = []
    rng = np.random.default_rng(42)

    def _open(sz, noise=0.08):
        img = np.zeros((sz, sz), np.float32)
        cx, cy = sz//2, sz//2
        _cv2.ellipse(img, (cx,cy), (sz//2-1, sz//3), 0, 0, 360, 0.85, -1)
        ir = int(sz*0.28)
        _cv2.circle(img, (cx,cy), ir, 0.45, -1)
        _cv2.circle(img, (cx,cy), int(ir*0.45), 0.05, -1)
        _cv2.circle(img, (cx-ir//3, cy-ir//3), 2, 0.95, -1)
        img += rng.normal(0, noise, img.shape).astype(np.float32)
        return np.clip(img, 0, 1)

    def _closed(sz, noise=0.06):
        img = np.zeros((sz, sz), np.float32)
        cx, cy = sz//2, sz//2
        _cv2.ellipse(img, (cx,cy), (sz//2-1, sz//6), 0, 0, 360, 0.75, -1)
        for i in range(-sz//3, sz//3, 3):
            _cv2.line(img, (cx+i, cy-sz//6),
                      (cx+i+int(rng.integers(-2,3)), cy-sz//6-3), 0.3, 1)
        img += rng.normal(0, noise, img.shape).astype(np.float32)
        return np.clip(img, 0, 1)

    def _save(arr, label, idx):
        if save_dir is None:
            return f"synthetic_{label}_{idx}"
        sub = "awake" if label == 1 else "sleepy"
        d   = os.path.join(save_dir, "train", sub)
        os.makedirs(d, exist_ok=True)
        path = os.path.join(d, f"synth_{idx:05d}.png")
        _cv2.imwrite(path, (arr * 255).astype(np.uint8))
        return path

    for i in range(n_open):
        img   = _open(image_size, rng.uniform(0.04, 0.12))
        shift = int(rng.integers(-3, 4))
        img   = np.roll(img, shift, axis=1)
        arr   = img[np.newaxis].astype(np.float32)
        path  = _save(img, 1, i)
        samples.append(EyeSample(path, 1,
                                 array=arr if save_dir is None else None))

    for i in range(n_closed):
        img  = _closed(image_size, rng.uniform(0.03, 0.09))
        arr  = img[np.newaxis].astype(np.float32)
        path = _save(img, 0, n_open + i)
        samples.append(EyeSample(path, 0,
                                 array=arr if save_dir is None else None))

    random.shuffle(samples)
    n_o = sum(1 for s in samples if s.label==1)
    n_c = sum(1 for s in samples if s.label==0)
    print(f"  Synthetic dataset: {n_o} open + {n_c} closed images")
    return samples
