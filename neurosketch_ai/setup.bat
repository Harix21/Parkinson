@echo off
REM Setup script for NeuroSketch AI - Windows
REM RECOMMENDED: Use setup.ps1 (PowerShell) or install official Python from python.org

echo.
echo ============================================================
echo NeuroSketch AI - Parkinson's Detection System Setup
echo ============================================================
echo.
echo NOTE: If this fails, see SETUP_HELP.md for alternative solutions
echo.

REM Check Python version
python --version >nul 2>&1
if errorlevel 1 (
    echo ERROR: Python is not installed or not in PATH
    echo Please see SETUP_HELP.md for setup instructions
    pause
    exit /b 1
)

REM Simple approach - install directly with pip (no venv)
echo Installing dependencies...
pip install -r requirements.txt --upgrade

if errorlevel 1 (
    echo.
    echo ERROR: Failed to install dependencies
    echo Please see SETUP_HELP.md for alternative solutions
    pause
    exit /b 1
)

echo.
echo ============================================================
echo Setup Complete!
echo ============================================================
echo.
echo To run the application:
echo python main.py
echo.
pause

echo 1. Generate models (required on first run):
echo    python main.py --train
echo.
echo 2. Launch application:
echo    python main.py
echo.
echo ============================================================
echo.
pause
