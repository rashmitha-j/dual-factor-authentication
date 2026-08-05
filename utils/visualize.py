"""
Visualization Utilities
========================
Generates plots for:
  1. Training curves   (loss + accuracy per epoch)
  2. Eye crop grid     (sample open/closed crops from dataset)
  3. CNN feature maps  (first conv layer activation visualisation)
  4. ROC curve         (for benchmark evaluation)
  5. Confusion matrix  (colour-coded heatmap)

All functions save PNG files and optionally display them.
Requires matplotlib (pip install matplotlib).
"""

from __future__ import annotations

import os
from typing import List, Optional, Tuple

import cv2
import numpy as np


def _require_matplotlib():
    try:
        import matplotlib
        matplotlib.use("Agg")   # non-interactive backend (no display needed)
        import matplotlib.pyplot as plt
        return plt
    except ImportError:
        raise ImportError(
            "matplotlib is required for visualisation.\n"
            "Install with: pip install matplotlib"
        )


# ── 1. Training curves ───────────────────────────────────────────────

def plot_training_curves(
    history: List[dict],
    save_path: str = "models/training_curves.png",
    show: bool = False,
) -> str:
    """
    Plot loss and accuracy curves from training history.

    Parameters
    ----------
    history   : list of epoch dicts from train.py
                Each dict: {"epoch", "train": {"loss","accuracy"}, "val": {...}, "lr"}
    save_path : output PNG path
    show      : call plt.show() (requires display)

    Returns
    -------
    save_path (for chaining)
    """
    plt = _require_matplotlib()

    epochs   = [h["epoch"]               for h in history]
    trn_loss = [h["train"]["loss"]        for h in history]
    val_loss = [h["val"]["loss"]          for h in history]
    trn_acc  = [h["train"]["accuracy"]*100 for h in history]
    val_acc  = [h["val"]["accuracy"]*100   for h in history]
    lr_vals  = [h.get("lr", 0)            for h in history]

    fig, axes = plt.subplots(1, 3, figsize=(15, 4))
    fig.suptitle("Eye-State CNN Training", fontsize=13, fontweight="bold")

    # Loss
    ax = axes[0]
    ax.plot(epochs, trn_loss, "-o", label="Train",      color="#3b8bd4", lw=1.5, ms=4)
    ax.plot(epochs, val_loss,  "-o", label="Validation", color="#e85d24", lw=1.5, ms=4)
    ax.set_title("Loss (cross-entropy)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.legend(); ax.grid(True, alpha=0.2)

    # Accuracy
    ax = axes[1]
    ax.plot(epochs, trn_acc, "-o", label="Train",      color="#3b8bd4", lw=1.5, ms=4)
    ax.plot(epochs, val_acc,  "-o", label="Validation", color="#e85d24", lw=1.5, ms=4)
    best_val = max(val_acc)
    ax.axhline(best_val, color="#1d9e75", lw=0.8, ls="--",
               label=f"Best val {best_val:.1f}%")
    ax.set_title("Accuracy (%)")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(max(0, min(trn_acc)-5), 101)
    ax.legend(); ax.grid(True, alpha=0.2)

    # Learning rate
    ax = axes[2]
    ax.plot(epochs, lr_vals, "-o", color="#8b5cf6", lw=1.5, ms=4)
    ax.set_title("Learning Rate Schedule")
    ax.set_xlabel("Epoch"); ax.set_ylabel("LR")
    ax.set_yscale("log"); ax.grid(True, alpha=0.2)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"  Training curves → {save_path}")
    return save_path


# ── 2. Eye crop grid ─────────────────────────────────────────────────

def plot_eye_crop_grid(
    dataset,
    n_open:   int = 8,
    n_closed: int = 8,
    save_path: str = "models/eye_crops_grid.png",
    show: bool = False,
    image_size: int = 24,
) -> str:
    """
    Display a grid of sample eye crops from the dataset.

    Parameters
    ----------
    dataset   : MRLDataset or SyntheticDataset with .samples list
    n_open    : number of open-eye samples to show
    n_closed  : number of closed-eye samples to show
    """
    plt = _require_matplotlib()

    open_samples   = [s for s in dataset.samples if s.label == 1][:n_open]
    closed_samples = [s for s in dataset.samples if s.label == 0][:n_closed]

    cols = max(n_open, n_closed)
    fig, axes = plt.subplots(2, cols, figsize=(cols * 1.2, 3.2))
    fig.suptitle("Sample Eye Crops (MRL Dataset)", fontsize=11, fontweight="bold")

    label_colors = ["#e85d24", "#3b8bd4"]   # closed=red, open=blue

    for row, (samples, label_str, color) in enumerate([
        (closed_samples, "Closed (0)", label_colors[0]),
        (open_samples,   "Open (1)",   label_colors[1]),
    ]):
        axes[row][0].set_ylabel(label_str, color=color, fontsize=9, fontweight="bold")
        for col in range(cols):
            ax = axes[row][col]
            ax.axis("off")
            if col < len(samples):
                img = samples[col].load(image_size)[0]
                ax.imshow(img, cmap="gray", vmin=0, vmax=1, interpolation="nearest")
                for spine in ax.spines.values():
                    spine.set_visible(True)
                    spine.set_color(color)
                    spine.set_linewidth(1.5)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"  Eye crop grid → {save_path}")
    return save_path


# ── 3. CNN feature maps ───────────────────────────────────────────────

def plot_feature_maps(
    model,
    sample_img: np.ndarray,
    layer_idx:  int = 0,
    save_path:  str = "models/feature_maps.png",
    show: bool = False,
    max_maps:   int = 16,
) -> str:
    """
    Visualise the first conv layer's activation maps for a sample image.

    Parameters
    ----------
    model      : EyeStateCNN
    sample_img : (1, H, W) float32 eye crop
    layer_idx  : which layer in model._layers to visualise (default 0 = conv1)
    """
    plt = _require_matplotlib()

    # Forward pass up to the chosen layer
    model.training = False
    x = sample_img[np.newaxis]          # add batch dim → (1, 1, H, W)
    for i, layer in enumerate(model._layers):
        x = layer.forward(x, training=False)
        if i == layer_idx:
            break

    # x shape: (1, C_out, H_out, W_out)
    maps = x[0]                         # (C_out, H_out, W_out)
    n_maps = min(maps.shape[0], max_maps)
    cols   = 8
    rows   = (n_maps + cols - 1) // cols

    fig, axes = plt.subplots(rows + 1, max(cols, 1),
                              figsize=(cols * 1.2, (rows + 1) * 1.2))
    fig.suptitle(f"Layer {layer_idx} ({model._layers[layer_idx].__class__.__name__}) "
                 f"Feature Maps", fontsize=10, fontweight="bold")

    # Original image top row
    for col in range(cols):
        ax = axes[0][col] if rows > 0 else axes[col]
        ax.axis("off")
    ax0 = axes[0][0] if rows > 0 else axes[0]
    ax0.imshow(sample_img[0], cmap="gray", vmin=0, vmax=1)
    ax0.set_title("Input", fontsize=7)
    ax0.axis("off")

    # Feature maps
    for i in range(n_maps):
        row = i // cols + 1
        col = i % cols
        ax  = axes[row][col] if hasattr(axes[0], "__len__") else axes[col]
        fmap = maps[i]
        fmap = (fmap - fmap.min()) / (fmap.max() - fmap.min() + 1e-8)
        ax.imshow(fmap, cmap="viridis", interpolation="nearest")
        ax.set_title(f"#{i}", fontsize=6)
        ax.axis("off")

    # Hide unused axes
    for i in range(n_maps, rows * cols):
        row = i // cols + 1
        col = i % cols
        if hasattr(axes[row], "__len__"):
            axes[row][col].axis("off")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"  Feature maps → {save_path}")
    return save_path


# ── 4. ROC curve ─────────────────────────────────────────────────────

def plot_roc_curve(
    fpr: np.ndarray,
    tpr: np.ndarray,
    eer_value: float,
    eer_threshold: float,
    auc_value: float,
    save_path: str = "models/roc_curve.png",
    show: bool = False,
) -> str:
    """Plot ROC curve with EER point and AUC annotation."""
    plt = _require_matplotlib()

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot(fpr, tpr, color="#3b8bd4", lw=2, label=f"ROC (AUC = {auc_value:.3f})")
    ax.plot([0, 1], [0, 1], "k--", lw=0.8, alpha=0.4, label="Random")
    ax.plot([eer_value], [1 - eer_value], "o", color="#e85d24", ms=9,
            label=f"EER = {eer_value*100:.1f}%  (thresh={eer_threshold:.3f})")
    ax.fill_between(fpr, tpr, alpha=0.08, color="#3b8bd4")
    ax.set_xlabel("FAR (False Acceptance Rate)")
    ax.set_ylabel("TAR (True Acceptance Rate)")
    ax.set_title("ROC Curve — Liveness Verification")
    ax.legend(loc="lower right", fontsize=9)
    ax.grid(True, alpha=0.2)
    ax.set_xlim(-0.01, 1.01)
    ax.set_ylim(-0.01, 1.01)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"  ROC curve → {save_path}")
    return save_path


# ── 5. Confusion matrix heatmap ───────────────────────────────────────

def plot_confusion_matrix(
    cm: np.ndarray,
    class_names: Tuple[str, ...] = ("Closed (0)", "Open (1)"),
    save_path: str = "models/confusion_matrix.png",
    show: bool = False,
) -> str:
    """Plot a colour-coded confusion matrix heatmap."""
    plt = _require_matplotlib()

    fig, ax = plt.subplots(figsize=(5, 4))
    im = ax.imshow(cm, interpolation="nearest", cmap="Blues")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    ax.set_xticks(range(len(class_names)))
    ax.set_yticks(range(len(class_names)))
    ax.set_xticklabels(class_names, rotation=30, ha="right", fontsize=9)
    ax.set_yticklabels(class_names, fontsize=9)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    ax.set_title("Confusion Matrix")

    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            color = "white" if cm[i, j] > thresh else "black"
            ax.text(j, i, f"{cm[i, j]}", ha="center", va="center",
                    color=color, fontsize=13, fontweight="bold")

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"  Confusion matrix → {save_path}")
    return save_path


# ── 6. EAR calibration timeline ───────────────────────────────────────

def plot_ear_timeline(
    ear_values: List[float],
    threshold: float,
    mean_open: float,
    mean_closed: float,
    save_path: str = "models/ear_calibration.png",
    show: bool = False,
) -> str:
    """Plot EAR timeline from calibration session."""
    plt = _require_matplotlib()

    fig, ax = plt.subplots(figsize=(13, 4))
    frames = list(range(len(ear_values)))

    ax.plot(frames, ear_values, color="#3b8bd4", lw=0.9, label="EAR", alpha=0.85)
    ax.fill_between(frames, ear_values,
                    where=[e < threshold for e in ear_values],
                    color="#e85d24", alpha=0.30, label="Blink detected")
    ax.axhline(threshold,   color="#e85d24", lw=1.5, ls="--",
               label=f"Threshold = {threshold:.3f}")
    ax.axhline(mean_open,   color="#1d9e75", lw=1.0, ls=":",
               label=f"Mean open = {mean_open:.3f}")
    ax.axhline(mean_closed, color="#ba7517", lw=1.0, ls=":",
               label=f"Mean closed = {mean_closed:.3f}")

    ax.set_xlabel("Frame")
    ax.set_ylabel("EAR")
    ax.set_title("EAR Calibration Timeline")
    ax.set_ylim(0, max(ear_values) * 1.15 if ear_values else 0.5)
    ax.legend(loc="upper right", fontsize=9)
    ax.grid(True, alpha=0.2)

    plt.tight_layout()
    os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close(fig)
    print(f"  EAR calibration plot → {save_path}")
    return save_path


# ── 7. OpenCV eye crop debug window ──────────────────────────────────

def show_eye_crops_cv2(
    left_crop:  np.ndarray,
    right_crop: np.ndarray,
    left_label: str  = "?",
    right_label: str = "?",
    scale: int = 6,
    wait_ms: int = 0,
):
    """
    Display left and right eye crops in an OpenCV window (blocking).
    Useful for debugging the extraction pipeline without running a full session.

    Parameters
    ----------
    left_crop, right_crop : (1, H, W) float32
    scale : upscale factor for visibility (default 6 → 24px becomes 144px)
    """
    size = left_crop.shape[1]
    def _render(crop, label):
        img  = (crop[0] * 255).astype(np.uint8)
        img  = cv2.resize(img, (size * scale, size * scale),
                          interpolation=cv2.INTER_NEAREST)
        bgr  = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        col  = (0, 200, 80) if "open" in label.lower() else (60, 60, 210)
        cv2.rectangle(bgr, (0, 0), (bgr.shape[1]-1, bgr.shape[0]-1), col, 2)
        cv2.putText(bgr, label, (6, bgr.shape[0]-8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, col, 1, cv2.LINE_AA)
        return bgr

    l_img = _render(left_crop,  f"L: {left_label}")
    r_img = _render(right_crop, f"R: {right_label}")
    combined = np.hstack([l_img, r_img])
    cv2.imshow("Eye Crops Debug", combined)
    cv2.waitKey(wait_ms)
