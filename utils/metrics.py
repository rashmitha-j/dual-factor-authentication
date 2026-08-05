

from __future__ import annotations

import numpy as np
from typing import Tuple, Dict


# ── Basic metrics ─────────────────────────────────────────────────────

def accuracy(logits_or_preds: np.ndarray, labels: np.ndarray) -> float:
    """
    Compute accuracy.

    Parameters
    ----------
    logits_or_preds : (N, C) logits  or  (N,) integer predictions
    labels          : (N,) integer ground-truth labels
    """
    if logits_or_preds.ndim == 2:
        preds = np.argmax(logits_or_preds, axis=1)
    else:
        preds = logits_or_preds.astype(int)
    return float((preds == labels).mean())


def precision_recall_f1(
    preds: np.ndarray,
    labels: np.ndarray,
    pos_class: int = 1,
) -> Dict[str, float]:
    """
    Binary precision, recall, F1 for a given positive class.

    Returns
    -------
    dict with keys: precision, recall, f1, tp, fp, tn, fn
    """
    p = (preds == pos_class)
    t = (labels == pos_class)

    tp = int(( p &  t).sum())
    fp = int(( p & ~t).sum())
    tn = int((~p & ~t).sum())
    fn = int((~p &  t).sum())

    precision = tp / max(tp + fp, 1)
    recall    = tp / max(tp + fn, 1)
    f1        = 2 * precision * recall / max(precision + recall, 1e-9)

    return {
        "precision": round(float(precision), 4),
        "recall":    round(float(recall),    4),
        "f1":        round(float(f1),        4),
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def confusion_matrix(
    preds: np.ndarray,
    labels: np.ndarray,
    n_classes: int = 2,
) -> np.ndarray:
    """
    Compute (n_classes × n_classes) confusion matrix.
    cm[true][pred] = count.
    """
    cm = np.zeros((n_classes, n_classes), dtype=int)
    for t, p in zip(labels, preds):
        if 0 <= t < n_classes and 0 <= p < n_classes:
            cm[int(t)][int(p)] += 1
    return cm


def print_confusion_matrix(cm: np.ndarray, class_names=("closed", "open")):
    """Pretty-print a 2×2 confusion matrix."""
    n = len(class_names)
    col_w = max(10, max(len(c) for c in class_names) + 2)
    header = f"{'':>{col_w}}" + "".join(f"{c:>{col_w}}" for c in class_names)
    print(header)
    for i, row_name in enumerate(class_names):
        row = f"{row_name:>{col_w}}" + "".join(f"{cm[i][j]:>{col_w}}" for j in range(n))
        print(row)


# ── ROC / AUC / EER ───────────────────────────────────────────────────

def roc_curve(
    scores: np.ndarray,
    labels: np.ndarray,
    pos_class: int = 1,
    n_thresholds: int = 300,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Compute ROC curve points.

    Parameters
    ----------
    scores    : (N,) probability or score for the positive class
    labels    : (N,) binary ground-truth (0 or 1)
    pos_class : which label is "positive" (default 1 = open)

    Returns
    -------
    fpr        : (T,) false positive rates
    tpr        : (T,) true positive rates  (= TAR for biometrics)
    thresholds : (T,) decision thresholds
    """
    thresholds = np.linspace(0.0, 1.0, n_thresholds)
    n_pos = (labels == pos_class).sum()
    n_neg = (labels != pos_class).sum()

    fpr_list, tpr_list = [], []
    for thresh in thresholds:
        preds = (scores >= thresh).astype(int)
        tp = ((preds == 1) & (labels == pos_class)).sum()
        fp = ((preds == 1) & (labels != pos_class)).sum()
        tpr_list.append(tp / max(n_pos, 1))
        fpr_list.append(fp / max(n_neg, 1))

    return (
        np.array(fpr_list,  dtype=np.float32),
        np.array(tpr_list,  dtype=np.float32),
        thresholds.astype(np.float32),
    )


def auc(fpr: np.ndarray, tpr: np.ndarray) -> float:
    """Area under the ROC curve via trapezoidal rule."""
    _trapz = getattr(np, "trapezoid", getattr(np, "trapz", None))
    return float(_trapz(tpr[::-1], fpr[::-1]))


def eer(
    fpr: np.ndarray,
    tpr: np.ndarray,
    thresholds: np.ndarray,
) -> Tuple[float, float]:
    """
    Equal Error Rate: the point where FAR == FRR (1 - TPR).

    Returns
    -------
    (eer_value, eer_threshold)
    """
    frr = 1.0 - tpr
    diff = np.abs(fpr - frr)
    idx  = int(np.argmin(diff))
    eer_val   = float((fpr[idx] + frr[idx]) / 2.0)
    eer_thresh = float(thresholds[idx])
    return round(eer_val, 4), round(eer_thresh, 4)


# ── Full classification report ────────────────────────────────────────

def classification_report(
    preds: np.ndarray,
    labels: np.ndarray,
    class_names: tuple = ("closed", "open"),
) -> str:
    """
    Formatted per-class precision / recall / F1 + weighted averages.
    Mirrors sklearn's classification_report output style.
    """
    lines = []
    lines.append(f"{'':>12}  {'precision':>10}  {'recall':>10}  {'f1':>10}  {'support':>9}")
    lines.append("")

    all_p, all_r, all_f, all_s = [], [], [], []
    for cls_idx, cls_name in enumerate(class_names):
        m = precision_recall_f1(preds, labels, pos_class=cls_idx)
        support = int((labels == cls_idx).sum())
        lines.append(
            f"  {cls_name:>10}  {m['precision']:>10.3f}  {m['recall']:>10.3f}"
            f"  {m['f1']:>10.3f}  {support:>9}"
        )
        all_p.append(m["precision"] * support)
        all_r.append(m["recall"]    * support)
        all_f.append(m["f1"]        * support)
        all_s.append(support)

    total = sum(all_s)
    wa_p  = sum(all_p) / max(total, 1)
    wa_r  = sum(all_r) / max(total, 1)
    wa_f  = sum(all_f) / max(total, 1)
    lines.append("")
    lines.append(
        f"  {'weighted avg':>10}  {wa_p:>10.3f}  {wa_r:>10.3f}"
        f"  {wa_f:>10.3f}  {total:>9}"
    )
    lines.append(f"\n  Overall accuracy : {accuracy(preds, labels)*100:.2f}%")
    return "\n".join(lines)


# ── Running average (used during training) ────────────────────────────

class RunningAverage:
    """Accumulates values and computes a running mean."""
    def __init__(self):
        self._sum   = 0.0
        self._count = 0

    def update(self, value: float, n: int = 1):
        self._sum   += value * n
        self._count += n

    @property
    def value(self) -> float:
        return self._sum / max(self._count, 1)

    def reset(self):
        self._sum   = 0.0
        self._count = 0
