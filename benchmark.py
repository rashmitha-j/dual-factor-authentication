

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from utils.metrics import (
    accuracy, precision_recall_f1, confusion_matrix,
    print_confusion_matrix, roc_curve, auc, eer,
    classification_report,
)
from utils.visualize import plot_roc_curve, plot_confusion_matrix


# ── Trial result ──────────────────────────────────────────────────────

@dataclass
class TrialResult:
    source:             str
    label:              str      # "genuine" | "spoof"
    prediction:         str      # "pass"    | "fail"
    confidence:         float
    elapsed_s:          float
    challenges_passed:  int
    challenges_total:   int
    total_blinks:       int

    @property
    def correct(self) -> bool:
        return (self.label == "genuine" and self.prediction == "pass") or \
               (self.label == "spoof"   and self.prediction == "fail")


# ── Benchmark report ──────────────────────────────────────────────────

@dataclass
class BenchmarkReport:
    trials: List[TrialResult] = field(default_factory=list)

    def _genuine(self): return [t for t in self.trials if t.label == "genuine"]
    def _spoof(self):   return [t for t in self.trials if t.label == "spoof"]

    @property
    def tar(self) -> float:
        g = self._genuine()
        return sum(1 for t in g if t.prediction == "pass") / max(len(g), 1)

    @property
    def frr(self) -> float: return 1.0 - self.tar

    @property
    def trr(self) -> float:
        s = self._spoof()
        return sum(1 for t in s if t.prediction == "fail") / max(len(s), 1)

    @property
    def far(self) -> float: return 1.0 - self.trr

    @property
    def overall_accuracy(self) -> float:
        return sum(1 for t in self.trials if t.correct) / max(len(self.trials), 1)

    def _roc_data(self):
        scores = np.array([t.confidence for t in self.trials], dtype=np.float32)
        labels = np.array([1 if t.label == "genuine" else 0
                           for t in self.trials], dtype=np.int32)
        return scores, labels

    def compute_eer(self) -> Tuple[float, float]:
        scores, labels = self._roc_data()
        fpr, tpr, thresholds = roc_curve(scores, labels, pos_class=1)
        return eer(fpr, tpr, thresholds)

    def compute_auc(self) -> float:
        scores, labels = self._roc_data()
        fpr, tpr, _ = roc_curve(scores, labels, pos_class=1)
        return round(auc(fpr, tpr), 4)

    def print_report(self):
        eer_val, eer_thresh = self.compute_eer()
        auc_val             = self.compute_auc()
        sep = "─" * 54

        print(f"\n{sep}")
        print(f"  Liveness Verification — Benchmark Report")
        print(sep)
        print(f"  Total trials   : {len(self.trials)}")
        print(f"    Genuine      : {len(self._genuine())}")
        print(f"    Spoof        : {len(self._spoof())}")
        print(sep)
        print(f"  TAR            : {self.tar*100:.1f}%   (genuine accepted)")
        print(f"  FRR            : {self.frr*100:.1f}%   (genuine rejected)")
        print(f"  TRR            : {self.trr*100:.1f}%   (spoof rejected)")
        print(f"  FAR            : {self.far*100:.1f}%   (spoof accepted)")
        print(f"  Overall Acc    : {self.overall_accuracy*100:.1f}%")
        print(sep)
        print(f"  EER            : {eer_val*100:.2f}%  @ threshold {eer_thresh:.3f}")
        print(f"  AUC (ROC)      : {auc_val:.4f}")
        print(sep)

        # Preds vs labels for confusion matrix
        preds  = np.array([1 if t.prediction == "pass" else 0 for t in self.trials])
        labels = np.array([1 if t.label == "genuine"   else 0 for t in self.trials])
        cm     = confusion_matrix(preds, labels, n_classes=2)

        print(f"\n  Confusion Matrix  (0=spoof/fail, 1=genuine/pass)")
        print_confusion_matrix(cm, class_names=("spoof", "genuine"))

        print()
        print("  Per-class metrics:")
        print(classification_report(preds, labels,
                                    class_names=("spoof", "genuine")))

        # Timing
        elapsed = [t.elapsed_s for t in self.trials]
        print(f"\n  Mean session time : {np.mean(elapsed):.1f}s")
        print(f"  Mean confidence   : genuine={np.mean([t.confidence for t in self._genuine()]):.3f}"
              f"  spoof={np.mean([t.confidence for t in self._spoof()]):.3f}")
        print()

    def save_json(self, path: str):
        eer_val, eer_thresh = self.compute_eer()
        data = {
            "summary": {
                "n_trials":  len(self.trials),
                "n_genuine": len(self._genuine()),
                "n_spoof":   len(self._spoof()),
                "TAR":       round(self.tar,  4),
                "FRR":       round(self.frr,  4),
                "TRR":       round(self.trr,  4),
                "FAR":       round(self.far,  4),
                "accuracy":  round(self.overall_accuracy, 4),
                "EER":       eer_val,
                "EER_threshold": eer_thresh,
                "AUC":       self.compute_auc(),
            },
            "trials": [
                {"source": t.source, "label": t.label,
                 "prediction": t.prediction, "correct": t.correct,
                 "confidence": t.confidence, "elapsed_s": t.elapsed_s}
                for t in self.trials
            ],
        }
        with open(path, "w") as f:
            json.dump(data, f, indent=2)
        print(f"  Report → {path}")

    def plot_roc(self, save_path: str = "models/benchmark_roc.png"):
        eer_val, eer_thresh = self.compute_eer()
        auc_val             = self.compute_auc()
        scores, labels = self._roc_data()
        fpr_v, tpr_v, _ = roc_curve(scores, labels, pos_class=1)
        plot_roc_curve(fpr_v, tpr_v, eer_val, eer_thresh, auc_val,
                       save_path=save_path)

    def plot_cm(self, save_path: str = "models/benchmark_cm.png"):
        preds  = np.array([1 if t.prediction == "pass" else 0 for t in self.trials])
        labels = np.array([1 if t.label == "genuine"   else 0 for t in self.trials])
        cm     = confusion_matrix(preds, labels, n_classes=2)
        plot_confusion_matrix(cm, class_names=("Spoof (0)", "Genuine (1)"),
                              save_path=save_path)


# ── Synthetic benchmark ───────────────────────────────────────────────

def run_synthetic_benchmark(
    n_genuine:      int = 20,
    n_spoof:        int = 20,
    num_challenges: int = 3,
    model_path:     str = "models/eye_cnn.pkl",
) -> BenchmarkReport:
    """
    Simulate genuine users and spoof attacks without any video files.
    Uses the demos/simulation.py pipeline with the trained CNN.
    """
    from pipeline.verifier import LivenessVerifier
    from demos.simulation import run_simulation, _challenge_sequence
    from challenge.engine import ChallengeEngine, ChallengeEvaluator
    from pipeline.blink_detector import BlinkDetector
    from pipeline.landmark_detector import FaceResult

    report = BenchmarkReport()

    def _run_trial(is_genuine: bool, seed: int) -> TrialResult:
        rng = np.random.default_rng(seed)

        verifier = LivenessVerifier(
            model_path=model_path,
            num_challenges=num_challenges,
            challenge_timeout=15,
            display=False,
        )
        engine    = verifier.challenge_engine
        blink_det = verifier.blink_detector
        evaluator = verifier.evaluator
        model     = verifier.model

        engine.reset(); blink_det.reset()
        challenge = engine.current
        evaluator.set_challenge(challenge)

        t0     = time.time()
        passed = False

        while not engine.is_complete:
            seq = list(_challenge_sequence(
                challenge.ctype,
                required_blinks=challenge.required_blinks,
            ))
            for (ear_l, ear_r, iris_x, eye_crop) in seq:
                if not is_genuine:
                    # Spoof: replace with static open eye (no blink)
                    import cv2 as _cv2
                    fake = np.zeros((24, 24), np.float32)
                    _cv2.ellipse(fake, (12,12), (10,7), 0, 0, 360, 0.8, -1)
                    _cv2.circle(fake,  (12,12), 4, 0.4, -1)
                    eye_crop = fake[np.newaxis]
                    ear_l = ear_r = 0.29 + float(rng.normal(0, 0.005))
                    iris_x = 0.5 + float(rng.normal(0, 0.005))

                face = FaceResult(
                    left_eye_crop=eye_crop, right_eye_crop=eye_crop,
                    left_ear=float(ear_l), right_ear=float(ear_r),
                    left_iris_x=float(iris_x), right_iris_x=float(iris_x),
                    landmarks=None, backend="synthetic",
                )
                bf = blink_det.process(face)

                if time.time() - t0 > num_challenges * 15:
                    break

                if evaluator.evaluate(bf):
                    next_ch = engine.advance()
                    if engine.is_complete:
                        passed = True
                    elif next_ch:
                        challenge = next_ch
                        evaluator.set_challenge(challenge)
                    break

            if passed or time.time() - t0 > num_challenges * 15:
                break

        elapsed        = time.time() - t0
        done, total    = engine.progress
        base           = done / max(1, total)
        speed          = max(0.0, 1.0 - elapsed / (total * 15 + 1e-6))
        conf           = base * 0.7 + speed * 0.3
        label          = "genuine" if is_genuine else "spoof"
        prediction     = "pass" if passed else "fail"

        return TrialResult(
            source=f"synthetic_{label}_{seed:04d}",
            label=label, prediction=prediction,
            confidence=round(conf, 3), elapsed_s=round(elapsed, 2),
            challenges_passed=done, challenges_total=total,
            total_blinks=blink_det.total_blinks,
        )

    print(f"\n  Synthetic benchmark: {n_genuine} genuine + {n_spoof} spoof trials")

    for i in range(n_genuine):
        r    = _run_trial(is_genuine=True, seed=i * 7)
        mark = "✓" if r.correct else "✗"
        report.trials.append(r)
        print(f"  {mark} genuine {i+1:02d}/{n_genuine}  "
              f"conf={r.confidence:.3f}  {'PASS' if r.prediction=='pass' else 'FAIL'}  "
              f"{r.elapsed_s:.1f}s")

    for i in range(n_spoof):
        r    = _run_trial(is_genuine=False, seed=i * 13 + 1000)
        mark = "✓" if r.correct else "✗"
        report.trials.append(r)
        print(f"  {mark} spoof   {i+1:02d}/{n_spoof}   "
              f"conf={r.confidence:.3f}  {'PASS' if r.prediction=='pass' else 'FAIL'}  "
              f"{r.elapsed_s:.1f}s")

    return report


# ── Video dataset benchmark ───────────────────────────────────────────

def run_video_benchmark(
    dataset_path:   str,
    num_challenges: int = 3,
    timeout:        int = 12,
    model_path:     str = "models/eye_cnn.pkl",
    no_display:     bool = True,
) -> BenchmarkReport:
    from pipeline.verifier import LivenessVerifier

    report  = BenchmarkReport()
    dataset = Path(dataset_path)

    for label in ("genuine", "spoof"):
        folder = dataset / label
        if not folder.exists():
            print(f"  Warning: {folder} not found — skipping")
            continue

        videos = sorted(list(folder.glob("*.mp4")) +
                        list(folder.glob("*.avi")) +
                        list(folder.glob("*.mov")))
        print(f"\n  Processing {len(videos)} {label} clips…")

        for vid in videos:
            verifier = LivenessVerifier(
                model_path=model_path,
                num_challenges=num_challenges,
                challenge_timeout=timeout,
                display=not no_display,
            )
            t0     = time.time()
            result = verifier.run(source=str(vid))
            elapsed = time.time() - t0

            trial = TrialResult(
                source=vid.name,
                label=label,
                prediction="pass" if result.passed else "fail",
                confidence=result.confidence_score,
                elapsed_s=round(elapsed, 2),
                challenges_passed=result.challenges_passed,
                challenges_total=result.challenges_total,
                total_blinks=result.total_blinks,
            )
            report.trials.append(trial)
            mark = "✓" if trial.correct else "✗"
            print(f"  {mark} {vid.name:<32s}  conf={trial.confidence:.3f}  "
                  f"{'PASS' if trial.prediction=='pass' else 'FAIL'}")

    return report


# ── CLI ───────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Liveness System Benchmark")
    p.add_argument("--dataset",     default="",
                   help="Path to dataset root (genuine/ + spoof/ subdirs)")
    p.add_argument("--simulate",    action="store_true",
                   help="Synthetic simulation (no videos needed)")
    p.add_argument("--genuine-n",   type=int, default=20)
    p.add_argument("--spoof-n",     type=int, default=20)
    p.add_argument("--challenges",  type=int, default=3)
    p.add_argument("--timeout",     type=int, default=12)
    p.add_argument("--model",       default="models/eye_cnn.pkl")
    p.add_argument("--output",      default="", help="Save JSON report")
    p.add_argument("--roc",         action="store_true", help="Save ROC curve plot")
    p.add_argument("--confusion-matrix", action="store_true",
                   help="Save confusion matrix plot")
    p.add_argument("--no-display",  action="store_true")
    args = p.parse_args()

    os.makedirs("models", exist_ok=True)

    if args.simulate or not args.dataset:
        report = run_synthetic_benchmark(
            n_genuine=args.genuine_n,
            n_spoof=args.spoof_n,
            num_challenges=args.challenges,
            model_path=args.model,
        )
    else:
        report = run_video_benchmark(
            dataset_path=args.dataset,
            num_challenges=args.challenges,
            timeout=args.timeout,
            model_path=args.model,
            no_display=args.no_display,
        )

    report.print_report()

    if args.output:
        report.save_json(args.output)
    if args.roc:
        report.plot_roc()
    if args.confusion_matrix:
        report.plot_cm()


if __name__ == "__main__":
    main()
