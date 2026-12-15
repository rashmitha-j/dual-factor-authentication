# Dual-Factor Authentication System

![Python](https://img.shields.io/badge/Python-3.11-blue)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-green)
![MediaPipe](https://img.shields.io/badge/MediaPipe-Face%20Tracking-orange)
![SQLite](https://img.shields.io/badge/Database-SQLite-blue)
![License](https://img.shields.io/badge/License-MIT-brightgreen)

A Python-based authentication system combining password verification, facial recognition, and eye-blink liveness verification.

## Overview

The Dual-Factor Authentication System extends an existing eye-blink liveness verification project by integrating password-based authentication with facial biometric verification.

The system requires users to pass two authentication factors:

1. **Knowledge factor:** A registered password.
2. **Biometric factor:** Facial recognition combined with an active eye-blink liveness challenge.

The system also provides user registration, encrypted biometric storage, login history, and a graphical dashboard.

## Features

- User registration with name, email, and password.
- Secure password hashing using Python's scrypt.
- Face enrollment using a webcam.
- Facial recognition using OpenCV YuNet and SFace models.
- Eye-blink challenge-response liveness verification.
- CNN-based eye-state classification.
- MediaPipe facial landmark detection.
- Encrypted facial biometric templates using Fernet.
- SQLite database for user information.
- Login history with success and failure records.
- Tkinter graphical dashboard.

## Authentication Workflow

```text
       START
         |
         v
   User Registration
         |
         v
   Store User Details
         |
         v
      LOGIN
         |
         v
   Enter Email and Password
         |
         v
   Verify Password
         |
         v
   Recognize Registered Face
         |
         v
   Eye-Blink Liveness Check
         |
         v
    All Checks Passed?
       /       \
     YES        NO
      |          |
      v          v
  Grant Access  Reject Login
      |
      v
  Save Login History
```

## Technologies Used

| Category             | Technologies   |
| -------------------- | -------------- |
| Programming Language | Python         |
| Computer Vision      | OpenCV         |
| Face Detection       | YuNet          |
| Face Recognition     | SFace          |
| Liveness Detection   | CNN, MediaPipe |
| Database             | SQLite         |
| Password Security    | Scrypt         |
| Biometric Encryption | Fernet         |
| GUI                  | Tkinter        |
| Testing              | unittest       |

## Project Structure

```text
dual-factor-authentication/
|
├── face_auth/
│   ├── database.py
│   ├── face_recognizer.py
│   ├── register.py
│   ├── login.py
│   ├── login_history.py
│   └── dashboard.py
|
├── models/
│   └── face_auth/
│       ├── face_detection_yunet_2023mar.onnx
│       └── face_recognition_sface_2021dec.onnx
|
├── pipeline/
├── cnn/
├── challenge/
├── dataset/
├── demos/
├── docs/
├── tests/
│   ├── test_all.py
│   └── test_face_auth_database.py
|
├── app.py
├── main.py
├── train.py
├── requirements.txt
├── .gitignore
└── README.md
```

## Installation and Setup

### 1. Clone the repository

```bash
git clone https://github.com/rashmitha-j/dual-factor-authentication.git
cd dual-factor-authentication
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

### 3. Activate the environment

Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

### 4. Install dependencies

```bash
pip install -r requirements.txt
```

### 5. Launch the application

```bash
python face_auth/dashboard.py
```

## How to Use

1. Open the application dashboard.
2. Select Register and enter your name, email, and password.
3. Complete facial enrollment using your webcam.
4. Return to the dashboard and select Login.
5. Enter your registered email and password.
6. Complete facial recognition.
7. Complete the randomized eye-blink liveness challenge.
8. Access is granted only when all required checks pass.
9. View previous login attempts in Login History.

## Eye-Blink Liveness Verification

The original liveness component uses:

- CNN-based open and closed eye classification.
- MediaPipe FaceLandmarker with 478 facial landmarks.
- Eye Aspect Ratio (EAR).
- Blink detection and state-machine logic.
- Randomized challenge-response verification.

Supported challenge types include:

- Single blink.
- Double blink.
- Triple blink.
- Slow blink.
- Look left.
- Look right.
- Open eyes wide.

## Facial Recognition

The authentication extension uses:

- YuNet for face detection.
- SFace for facial feature extraction.
- Normalized facial embeddings.
- Cosine similarity for comparing registered and login facial templates.

The face recognition threshold is a preliminary project setting and requires further calibration with multiple users and test conditions.

## Database and Security

The SQLite database stores:

- User details.
- Password hashes and salts.
- Encrypted facial biometric templates.
- Login history.

Security measures implemented:

- Password hashing using scrypt.
- Biometric template encryption using Fernet.
- Parameterized SQL queries.
- Separate storage of biometric encryption key and database file.
- Git ignore rules for local user data and secrets.

**Security note:** This is an academic prototype, not a production-certified authentication solution. The encryption key is stored locally, face matching thresholds require calibration, and blink challenges do not guarantee protection against sophisticated spoofing attacks. Production deployment would require stronger key management, rate limiting, additional anti-spoofing evaluation, and independent security testing.

## Testing

Run the authentication database tests:

```bash
python -m unittest tests.test_face_auth_database -v
```

Run the original liveness test suite:

```bash
python tests/test_all.py
```

Check installed dependencies:

```bash
pip check
```

Current verified results:

- Authentication database tests: 5 passed.
- Original liveness test suite: 1 passed.
- Dependency check: No broken requirements found.

These results reflect the tests currently executed, not complete security validation.

## Original Project Attribution

This project extends the original Eye Blink Challenge-Response Liveness Verification System.

**Original Author: Parthan VA**

M.Tech Information Security
College of Engineering Trivandrum (CET)

GitHub: https://github.com/parthan2001

Original repository: https://github.com/parthan2001/dual-factor-authentication

The original project's code and contributions retain their original attribution and licensing. Additional authentication features were developed as an extension.

## License

This project retains the original MIT License. See the `LICENSE` file for details.

## Future Improvements

- Email verification and password reset.
- Account lockout and login rate limiting.
- Improved facial recognition threshold calibration.
- Stronger biometric key management.
- Additional automated integration tests.
- Better anti-spoofing evaluation.
- Deployment with secure server-side authentication.
