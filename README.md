# Eye Blink Challenge-Response Liveness Verification System
![Python](https://img.shields.io/badge/Python-3.10-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Tracking-orange)
![License](https://img.shields.io/badge/License-MIT-brightgreen)

**Python · NumPy . CNN · MediaPipe · OpenCV · MRL Eye Dataset**

---

## Overview

The Eye Blink Challenge–Response Liveness Verification System is an active biometric authentication framework that combines **CNN-based eye state classification**, **MediaPipe facial landmark tracking**, and **randomized challenge–response verification** to distinguish genuine users from presentation attacks such as printed photographs and replay videos.

Unlike passive liveness detection methods, the system actively challenges the user with randomized blink and gaze tasks, making spoofing attacks significantly more difficult.

---

## Pipeline

```
MRL Eye Dataset
      ↓
CNN Training  (EyeStateCNN — open / closed eye classifier)
      ↓
Camera Frame
      ↓
Face Landmark Detection  (MediaPipe FaceLandmarker — 478 points)
      ↓
Extract Eye Region       (tight crop + CLAHE normalisation)
      ↓
CNN Prediction           (per-eye open/closed probability)
      ↓
Blink Detection          (CNN + EAR fusion state machine)
      ↓
Random Challenge         (7 types, randomised non-repeating sequence)
      ↓
Liveness Verification    (pass / fail + confidence score)
```

---

## Quick Start

```bash
# 1. Install dependencies
pip install numpy scipy opencv-python mediapipe Pillow matplotlib scikit-learn
# Windows: double-click setup_windows.bat

# 2. Train CNN (synthetic data — no dataset download needed)
python main.py --mode train --synthetic

# 3. Run demo (animated simulation, no camera)
python main.py --mode demo

# 4. Run live verification (webcam)
python main.py

# 5. Run on a video file
python main.py --mode video --input recording.mp4
```

---

## MRL Eye Dataset (recommended for real accuracy)

Download from: **http://mrl.cs.vsb.cz/eyedataset**

```bash
python main.py --mode train --data path/to/mrl_eye_dataset --epochs 20
python main.py
```

Dataset: 84,898 images · 37 subjects · 24×24 grayscale PGM/PNG  
Labels encoded in filename: `[subject]_[glasses]_[reflections]_[eye_state]_[gaze]`  
`eye_state`: 0 = closed, 1 = open

---

## CNN Architecture  (`cnn/model.py`)

```
Input (1, 24, 24) — grayscale normalised [0, 1]

Block 1:  Conv2D(1→32, 3×3) → BatchNorm → ReLU → MaxPool(2) → Dropout(0.25)
Block 2:  Conv2D(32→64, 3×3) → BatchNorm → ReLU → MaxPool(2) → Dropout(0.25)
Block 3:  Conv2D(64→128, 3×3) → BatchNorm → ReLU → MaxPool(2)

Classifier:  Flatten → Dense(1152→256) → ReLU → Dropout(0.5) → Dense(256→2)

Output:  logits [closed_score, open_score]
```

Implemented in **pure NumPy + SciPy** — no TensorFlow or PyTorch needed.  
Trained with Adam + cosine annealing LR schedule.

---

## Challenge Types

| Challenge      | Detection Method                          |
|----------------|-------------------------------------------|
| Blink ×1       | CNN closed→open edge + EAR confirmation   |
| Blink ×2       | 2× blink events with debounce             |
| Blink ×3       | 3× blink events                           |
| Slow blink     | Closed duration 250–1800 ms               |
| Look left      | Iris-proxy gaze held 14+ frames           |
| Look right     | Iris-proxy gaze held 14+ frames           |
| Open wide      | EAR > 0.34 held 22+ frames               |

---

## Project Structure

```
eye_liveness/
│
├── main.py                         ← Entry point 
├── train.py                        ← CNN training loop
│
├── cnn/
│   ├── layers.py                   ← Conv2D, BatchNorm, ReLU, MaxPool, Dense …
│   ├── model.py                    ← EyeStateCNN, Adam, CosineAnnealing
│   └── dataset.py                  ← MRLDataset, SyntheticDataset, DataLoader, Augmentor
│
├── pipeline/
│   ├── landmark_detector.py        ← MediaPipe FaceLandmarker + Haar fallback
│   ├── blink_detector.py           ← CNN+EAR fusion blink state machine
│   └── verifier.py                 ← Session orchestrator → SessionResult
│
├── challenge/
│   └── engine.py                   ← ChallengeEngine (random) + ChallengeEvaluator
│
├── utils/
│   └── overlay.py                  ← OpenCV HUD: eye crops, EAR gauge, challenge panel
│
├── demos/
│   └── simulation.py               ← Camera-free animated demo
│
├── tests/
│   └── test_all.py                 ← 25 unit tests
│
├── models/
│   ├── eye_cnn.pkl                 ← Saved CNN weights (after training)
│   └── face_landmarker.task        ← MediaPipe model (auto-downloaded)
│
├── requirements.txt
└── setup_windows.bat
```

---

## CLI Reference

```
python main.py [options]

Modes:
  --mode verify     Live webcam verification (default)
  --mode train      Train the CNN
  --mode demo       Animated simulation (no camera needed)
  --mode video      Verify from video file (--input required)

Training:
  --data PATH       MRL dataset root directory
  --synthetic       Use synthetic training data
  --epochs N        Training epochs (default 15)
  --batch N         Batch size (default 64)
  --lr FLOAT        Learning rate (default 0.001)
  --n-synth N       Synthetic samples (default 4000)

Verification:
  --model PATH      CNN weights path (default models/eye_cnn.pkl)
  --challenges N    Challenges per session (default 3)
  --timeout N       Seconds per challenge (default 15)
  --camera N        Camera device index (default 0)
  --no-display      Headless mode (no OpenCV window)
```

---

## Key Design Decisions

**Why pure-NumPy CNN?**  
Eliminates the TensorFlow/PyTorch install barrier. The 24×24 MRL images make
inference <2 ms per crop on CPU even without vectorisation.

**Why CNN + EAR fusion?**  
CNN alone can fail in low-contrast lighting; EAR alone is sensitive to face
angle. Fusing both signals (disagreement → fall back to EAR) improves
robustness without adding latency.

**Why MediaPipe FaceLandmarker?**  
478-point model gives sub-pixel iris localisation for accurate gaze detection.
Falls back to OpenCV Haar automatically if the model file is unavailable.

**Anti-spoofing entropy:**  
7 challenge types × non-repeating 3-slot selection = log₂(7×6×5) ≈ 7.9 bits
per session. Combine with a server-side nonce for replay protection.

---

## 👨‍💻 Author

**Parthan VA**

M.Tech Information Security

College of Engineering Trivandrum (CET)

GitHub: https://github.com/parthan2001

---

## 📄 License

This project is licensed under the MIT License.


