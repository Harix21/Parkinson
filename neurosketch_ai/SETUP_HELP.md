# Setup Guide - NeuroSketch AI

**IMPORTANT:** The current setup is failing due to issues with Microsoft Store Python 3.12.

## Quick Solution

You have two options:

### Option 1: Install Official Python (Recommended)
1. Download Python 3.11 from **https://www.python.org/downloads/**
2. During installation, **CHECK "Add Python to PATH"**
3. Uninstall the Microsoft Store Python 3.12:
   - Settings → Apps → App & features
   - Search for "Python 3.12"
   - Click and Uninstall
4. Then run in this folder:
   ```
   python -m pip install -r requirements.txt
   python main.py
   ```

### Option 2: Use Conda (Most Reliable)
1. Download Anaconda from **https://www.anaconda.com/download**
2. Install it
3. Open Anaconda Prompt and navigate to this folder
4. Run:
   ```
   conda create -n neurosketch python=3.11
   conda activate neurosketch
   pip install -r requirements.txt
   python main.py
   ```

### Option 3: Use Python from Microsoft Store (Workaround)
If you prefer to keep Microsoft Store Python:

```powershell
# Run these commands one at a time in PowerShell as Administrator:
python -c "import sys; print(sys.executable)"
pip install --upgrade setuptools wheel
pip install numpy pandas opencv-python scikit-learn tensorflow matplotlib Pillow scipy PyInstaller
python main.py
```

## Why This Happens
The Microsoft Store Python 3.12 has known issues with:
- Virtual environment creation
- Building packages from source (numpy, tensorflow, etc.)
- Package installation interruption handling

## Need Help?
If you need help setting up, let me know and I can assist with the installation of official Python from python.org.
