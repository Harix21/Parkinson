#!/bin/bash
# Setup script for NeuroSketch AI - macOS/Linux
# This script sets up the environment and installs dependencies

echo ""
echo "============================================================"
echo "NeuroSketch AI - Parkinson's Detection System Setup"
echo "============================================================"
echo ""

# Check Python version
if ! command -v python3 &> /dev/null; then
    echo "ERROR: Python3 is not installed"
    echo "Please install Python 3.10+ from python.org"
    exit 1
fi

# Create virtual environment
echo "[1/4] Creating virtual environment..."
if [ -d "venv" ]; then
    echo "Virtual environment already exists"
else
    python3 -m venv venv
    if [ $? -ne 0 ]; then
        echo "ERROR: Failed to create virtual environment"
        exit 1
    fi
fi

# Activate virtual environment
echo "[2/4] Activating virtual environment..."
source venv/bin/activate
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to activate virtual environment"
    exit 1
fi

# Upgrade pip
echo "[3/4] Upgrading pip..."
python -m pip install --upgrade pip --quiet

# Install requirements
echo "[4/4] Installing dependencies..."
pip install -r requirements.txt
if [ $? -ne 0 ]; then
    echo "ERROR: Failed to install dependencies"
    exit 1
fi

echo ""
echo "============================================================"
echo "Setup Complete!"
echo "============================================================"
echo ""
echo "Next steps:"
echo "1. Generate models (required on first run):"
echo "   python main.py --train"
echo ""
echo "2. Launch application:"
echo "   python main.py"
echo ""
echo "============================================================"
echo ""
