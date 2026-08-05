

from __future__ import annotations

import os
import pickle
from typing import Dict, List, Optional, Tuple

import numpy as np

from cnn.layers import (
    Conv2D, BatchNorm2D, ReLU, MaxPool2D, Dropout,
    Flatten, Dense, cross_entropy_loss, softmax
)

# Class labels
CLOSED = 0
OPEN   = 1
LABELS = ["closed", "open"]


class EyeStateCNN:
    """
    Lightweight CNN for binary eye-state classification.

    Parameters
    ----------
    input_size : int  (default 24 — matches MRL dataset)
    dropout_conv : float
    dropout_fc : float
    """

    def __init__(self, input_size: int = 24,
                 dropout_conv: float = 0.25,
                 dropout_fc: float = 0.5):
        self.input_size = input_size
        self.training   = True

        # Block 1
        self.conv1 = Conv2D(1, 32, 3, padding=1)
        self.bn1   = BatchNorm2D(32)
        self.relu1 = ReLU()
        self.pool1 = MaxPool2D(2)
        self.drop1 = Dropout(dropout_conv)

        # Block 2
        self.conv2 = Conv2D(32, 64, 3, padding=1)
        self.bn2   = BatchNorm2D(64)
        self.relu2 = ReLU()
        self.pool2 = MaxPool2D(2)
        self.drop2 = Dropout(dropout_conv)

        # Block 3
        self.conv3 = Conv2D(64, 128, 3, padding=1)
        self.bn3   = BatchNorm2D(128)
        self.relu3 = ReLU()
        self.pool3 = MaxPool2D(2)

        # Classifier
        flat_size  = 128 * (input_size // 8) * (input_size // 8)
        self.flat  = Flatten()
        self.fc1   = Dense(flat_size, 256)
        self.relu4 = ReLU()
        self.drop3 = Dropout(dropout_fc)
        self.fc2   = Dense(256, 2)

        self._layers = [
            self.conv1, self.bn1, self.relu1, self.pool1, self.drop1,
            self.conv2, self.bn2, self.relu2, self.pool2, self.drop2,
            self.conv3, self.bn3, self.relu3, self.pool3,
            self.flat,
            self.fc1, self.relu4, self.drop3,
            self.fc2,
        ]

    # ── Forward / backward ───────────────────────────────────────────

    def forward(self, x: np.ndarray) -> np.ndarray:
        """
        x : (N, 1, H, W) batch  or  (1, H, W) single image
        Returns logits (N, 2).
        """
        for layer in self._layers:
            x = layer.forward(x, training=self.training)
        return x

    def backward(self, dout: np.ndarray) -> None:
        for layer in reversed(self._layers):
            dout = layer.backward(dout)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Returns softmax probabilities (N, 2). Sets eval mode."""
        was_training = self.training
        self.training = False
        logits = self.forward(x)
        self.training = was_training
        return softmax(logits)

    def predict(self, x: np.ndarray) -> Tuple[int, float]:
        """
        Single-image inference.
        x : (1, H, W) numpy array, normalised [0,1]
        Returns (class_idx, confidence).
        """
        if x.ndim == 2:
            x = x[np.newaxis]   # add channel
        x = x[np.newaxis]       # add batch
        proba = self.predict_proba(x)[0]
        cls   = int(np.argmax(proba))
        return cls, float(proba[cls])

    # ── Parameter management ─────────────────────────────────────────

    def all_params_and_grads(self):
        """Yield (param_array, grad_array) pairs for the optimizer."""
        for layer in self._layers:
            for key in layer.params:
                if key in layer.grads:
                    yield layer.params[key], layer.grads[key]

    def zero_grad(self):
        for layer in self._layers:
            for key in layer.grads:
                layer.grads[key][:] = 0.0

    # ── Save / load ──────────────────────────────────────────────────

    def save(self, path: str):
        """Save all layer params (weights + running stats) as pickle."""
        state = {}
        for i, layer in enumerate(self._layers):
            if layer.params:
                state[i] = {k: v.copy() for k, v in layer.params.items()}
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as f:
            pickle.dump({"state": state, "input_size": self.input_size}, f)
        print(f"  Model saved → {path}")

    def load(self, path: str):
        """Load weights from a saved pickle file."""
        with open(path, "rb") as f:
            ckpt = pickle.load(f)
        state = ckpt["state"]
        for i, layer in enumerate(self._layers):
            if i in state:
                for k, v in state[i].items():
                    if k in layer.params:
                        layer.params[k][:] = v
        print(f"  Model loaded ← {path}")


# ── Adam Optimizer ────────────────────────────────────────────────────

class Adam:
    """
    Adam optimizer (Kingma & Ba, 2015).

    Parameters
    ----------
    lr      : learning rate (default 1e-3)
    beta1   : 1st moment decay (default 0.9)
    beta2   : 2nd moment decay (default 0.999)
    eps     : numerical stability (default 1e-8)
    wd      : weight decay (L2 regularisation, default 1e-4)
    """

    def __init__(self, model: EyeStateCNN,
                 lr: float = 1e-3, beta1: float = 0.9,
                 beta2: float = 0.999, eps: float = 1e-8,
                 wd: float = 1e-4):
        self.lr    = lr
        self.beta1 = beta1
        self.beta2 = beta2
        self.eps   = eps
        self.wd    = wd
        self.t     = 0
        # Initialise moment buffers
        self._ms = []
        self._vs = []
        for p, _ in model.all_params_and_grads():
            self._ms.append(np.zeros_like(p))
            self._vs.append(np.zeros_like(p))
        self._model = model

    def step(self):
        self.t += 1
        bc1 = 1 - self.beta1 ** self.t
        bc2 = 1 - self.beta2 ** self.t

        for idx, (p, g) in enumerate(self._model.all_params_and_grads()):
            if self.wd > 0:
                g = g + self.wd * p  # L2 penalty
            self._ms[idx] = self.beta1 * self._ms[idx] + (1 - self.beta1) * g
            self._vs[idx] = self.beta2 * self._vs[idx] + (1 - self.beta2) * g**2
            m_hat = self._ms[idx] / bc1
            v_hat = self._vs[idx] / bc2
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)


# ── Learning rate scheduler ───────────────────────────────────────────

class CosineAnnealing:
    """Cosine annealing LR schedule (Loshchilov & Hutter, 2017)."""

    def __init__(self, optimizer: Adam, T_max: int,
                 lr_min: float = 1e-5):
        self.opt    = optimizer
        self.T_max  = T_max
        self.lr_min = lr_min
        self.lr_max = optimizer.lr
        self.epoch  = 0

    def step(self):
        self.epoch += 1
        t = self.epoch % self.T_max
        self.opt.lr = self.lr_min + 0.5 * (self.lr_max - self.lr_min) * \
                      (1 + np.cos(np.pi * t / self.T_max))
