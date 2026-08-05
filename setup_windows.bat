@echo off
echo ============================================================
echo  Eye Blink Liveness Verification System - Windows Setup
echo ============================================================
echo.

python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python not found.
    echo Install from https://www.python.org/downloads/
    pause & exit /b 1
)
echo [OK] Python:
python --version

echo.
echo Installing dependencies...
pip install numpy scipy opencv-python mediapipe Pillow matplotlib scikit-learn

echo.
echo ============================================================
echo  Setup complete!
echo.
echo  Quick start (no camera, no dataset needed):
echo    python main.py --mode train --synthetic
echo    python main.py --mode demo
echo.
echo  With MRL dataset:
echo    python main.py --mode train --data path\to\mrl_eye_dataset
echo    python main.py
echo.
echo  MRL Dataset download:
echo    http://mrl.cs.vsb.cz/eyedataset
echo ============================================================
pause
