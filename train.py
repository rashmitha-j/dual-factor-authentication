

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from typing import List

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from cnn.model import EyeStateCNN, Adam, CosineAnnealing, cross_entropy_loss
from cnn.dataset import (MRLDataset, SyntheticDataset, DataLoader,
                          Augmentor, make_synthetic_dataset)


# ── Metrics ───────────────────────────────────────────────────────────

def accuracy(logits: np.ndarray, labels: np.ndarray) -> float:
    return float((np.argmax(logits, axis=1) == labels).mean())


def evaluate(model, loader) -> dict:
    model.training = False
    tot_loss = tot_acc = n = 0
    tp = fp = tn = fn = 0
    for X, y in loader:
        logits = model.forward(X)
        loss, _ = cross_entropy_loss(logits, y)
        preds = np.argmax(logits, axis=1)
        tot_loss += loss; tot_acc += accuracy(logits, y); n += 1
        tp += ((preds==1)&(y==1)).sum(); fp += ((preds==1)&(y==0)).sum()
        tn += ((preds==0)&(y==0)).sum(); fn += ((preds==0)&(y==1)).sum()
    model.training = True
    prec = tp / max(tp+fp, 1); rec = tp / max(tp+fn, 1)
    f1   = 2*prec*rec / max(prec+rec, 1e-9)
    return {"loss":     round(tot_loss/n, 4),
            "accuracy": round(tot_acc/n,  4),
            "precision":round(float(prec),4),
            "recall":   round(float(rec), 4),
            "f1":       round(float(f1),  4)}


def _bar(done: int, total: int, width: int = 30) -> str:
    filled = int(width * done / max(total, 1))
    return "[" + "█" * filled + "░" * (width - filled) + "]"


# ── Main training function ────────────────────────────────────────────

def train(
    data_root:      str   = "",
    use_synthetic:  bool  = False,
    epochs:         int   = 15,
    batch_size:     int   = 64,
    lr:             float = 1e-3,
    val_ratio:      float = 0.15,
    image_size:     int   = 24,
    model_out:      str   = "models/eye_cnn.pkl",
    log_out:        str   = "models/training_log.json",
    n_synthetic:    int   = 4000,
    max_per_class:  int   = 0,
):
    print()
    print("=" * 60)
    print("  Eye-State CNN Training")
    print("=" * 60)

    # ── Load dataset ──────────────────────────────────────────────────

    train_ds = val_ds = None

    if not use_synthetic and data_root:
        print(f"\n  Loading MRL dataset from: {data_root}")
        mpc = max_per_class if max_per_class > 0 else None
        ds  = MRLDataset(data_root, image_size=image_size, max_per_class=mpc)

        if ds.structure == "A" and ds.train and ds.val:
            # Pre-split dataset — use folders directly
            print("  Using pre-split train/val folders from Structure A")
            train_ds = ds.train
            val_ds   = ds.val
        else:
            # Subject-folder layout — make a random split
            print("  Structure B detected — creating random 85/15 split")
            train_ds, val_ds = ds.split(val_ratio=val_ratio)
    else:
        print("\n  Using SYNTHETIC dataset (no MRL data)")
        print("  For real accuracy: python train.py --data <path_to_mrl>")
        n_each  = n_synthetic // 2
        samples = make_synthetic_dataset(n_open=n_each, n_closed=n_each,
                                          image_size=image_size)
        train_ds, val_ds = SyntheticDataset(samples, image_size).split(val_ratio)

    aug   = Augmentor()
    train_loader = DataLoader(train_ds, batch_size=batch_size,
                               shuffle=True, augmentor=aug,
                               image_size=image_size)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size,
                               shuffle=False, image_size=image_size)

    # ── Model + optimiser ─────────────────────────────────────────────

    model     = EyeStateCNN(input_size=image_size)
    optimizer = Adam(model, lr=lr, wd=1e-4)
    scheduler = CosineAnnealing(optimizer, T_max=epochs)

    print(f"\n  Epochs   : {epochs}")
    print(f"  Batch    : {batch_size}")
    print(f"  LR       : {lr}")
    print(f"  Train    : {len(train_ds)} samples")
    print(f"  Val      : {len(val_ds)} samples")
    print()

    history: List[dict] = []
    best_val_acc = 0.0

    for epoch in range(1, epochs + 1):
        t0 = time.time()
        ep_loss = ep_acc = step = 0

        model.training = True
        for X, y in train_loader:
            model.zero_grad()
            logits = model.forward(X)
            loss, dlogits = cross_entropy_loss(logits, y)
            model.backward(dlogits)
            optimizer.step()
            ep_loss += loss; ep_acc += accuracy(logits, y); step += 1

            bar = _bar(step, len(train_loader))
            print(f"\r  Epoch {epoch:02d}/{epochs}  {bar}  "
                  f"loss={ep_loss/step:.4f}  acc={ep_acc/step*100:.1f}%  "
                  f"lr={optimizer.lr:.2e}", end="", flush=True)

        scheduler.step()
        print()

        val_m = evaluate(model, val_loader)
        elapsed = time.time() - t0
        trn_m   = {"loss": round(ep_loss/step,4), "accuracy": round(ep_acc/step,4)}

        print(f"           Train  loss={trn_m['loss']:.4f}  acc={trn_m['accuracy']*100:.1f}%")
        print(f"           Val    loss={val_m['loss']:.4f}  acc={val_m['accuracy']*100:.1f}%  "
              f"F1={val_m['f1']:.3f}  ({elapsed:.1f}s)")

        history.append({"epoch": epoch, "train": trn_m, "val": val_m,
                         "lr": round(optimizer.lr, 6), "elapsed_s": round(elapsed,1)})

        if val_m["accuracy"] > best_val_acc:
            best_val_acc = val_m["accuracy"]
            model.save(model_out)
            print(f"           ✓ Best saved  (val_acc={best_val_acc*100:.1f}%)")
        print()

    print("=" * 60)
    print(f"  Training complete")
    print(f"  Best val accuracy : {best_val_acc*100:.2f}%")
    print(f"  Model saved to    : {model_out}")
    print("=" * 60)

    os.makedirs(os.path.dirname(log_out) or ".", exist_ok=True)
    with open(log_out, "w") as f:
        json.dump(history, f, indent=2)
    print(f"  Log → {log_out}\n")

    return model, history


# ── CLI ───────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="Train Eye-State CNN")
    p.add_argument("--data",          default="",
                   help="Path to MRL dataset root (train/val/test folders)")
    p.add_argument("--synthetic",     action="store_true",
                   help="Use synthetic data (no dataset needed)")
    p.add_argument("--epochs",        type=int,   default=15)
    p.add_argument("--batch",         type=int,   default=64)
    p.add_argument("--lr",            type=float, default=1e-3)
    p.add_argument("--size",          type=int,   default=24)
    p.add_argument("--n-synth",       type=int,   default=4000,
                   help="Synthetic samples total (default 4000)")
    p.add_argument("--max-per-class", type=int,   default=0,
                   help="Cap images per class (0 = use all)")
    p.add_argument("--out",  default="models/eye_cnn.pkl")
    p.add_argument("--log",  default="models/training_log.json")
    args = p.parse_args()

    os.makedirs("models", exist_ok=True)
    train(
        data_root=args.data,
        use_synthetic=args.synthetic or not args.data,
        epochs=args.epochs,
        batch_size=args.batch,
        lr=args.lr,
        image_size=args.size,
        model_out=args.out,
        log_out=args.log,
        n_synthetic=args.n_synth,
        max_per_class=args.max_per_class,
    )


if __name__ == "__main__":
    main()
