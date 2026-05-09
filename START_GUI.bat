@echo off
cd /d "%~dp0"
echo ============================
echo   Neon Tracker Launcher
echo ============================
echo.

set "PY="
where py >nul 2>nul
if not errorlevel 1 set "PY=py -3"
if "%PY%"=="" where python >nul 2>nul
if "%PY%"=="" if not errorlevel 1 set "PY=python"
if "%PY%"=="" goto :nopython

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    %PY% -m venv .venv
)
call .venv\Scripts\activate.bat

echo [1/3] Checking packages...
python -c "import cv2, PIL, numpy" >nul 2>nul
if errorlevel 1 goto :install_deps
goto :check_ort

:install_deps
echo [1/3] Installing opencv, pillow, numpy...
python -m pip install --upgrade pip
pip install opencv-contrib-python==4.9.0.80 pillow==10.3.0 numpy==1.26.4
echo.

:check_ort
python -c "import onnxruntime" >nul 2>nul
if errorlevel 1 goto :install_ort
goto :check_lama

:install_ort
echo [2/3] Installing onnxruntime...
pip install onnxruntime
echo.

:check_lama
echo [3/3] Checking LaMa AI model...
python download_lama.py
echo.

echo Starting GUI...
python tracker_gui.py
goto :done

:nopython
echo ERROR: Python not found. Install Python 3.10+
:done
echo.
pause
