# NeuroSketch AI - Parkinson's Detection System Setup (PowerShell)
# IMPORTANT: This script requires Python from python.org (NOT Microsoft Store Python)
# See DEPENDENCY_INSTALLATION_ERROR.md for setup instructions

Write-Host ""
Write-Host "============================================================"
Write-Host "NeuroSketch AI - Parkinson's Detection System Setup"
Write-Host "============================================================"
Write-Host ""

# Check Python is installed and functional
$pythonPath = (Get-Command python -ErrorAction SilentlyContinue).Source
if (-not $pythonPath) {
    Write-Host "ERROR: Python is not installed or not in PATH"
    Write-Host ""
    Write-Host "Please follow the setup guide:"
    Write-Host "1. Open DEPENDENCY_INSTALLATION_ERROR.md"
    Write-Host "2. Or open SETUP_HELP.md"
    Write-Host ""
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host "✓ Found Python: $pythonPath"
Write-Host ""

# Test if pip is working
Write-Host "Testing pip..."
& python -m pip --version 2>&1 | Out-Null
if ($LASTEXITCODE -ne 0) {
    Write-Host "ERROR: pip is not working properly"
    Write-Host "Please see DEPENDENCY_INSTALLATION_ERROR.md"
    Read-Host "Press Enter to exit"
    exit 1
}
Write-Host "✓ pip is working"
Write-Host ""

# Install requirements
Write-Host "Installing dependencies from requirements.txt..."
Write-Host "(This may take 5-10 minutes - please wait...)"
Write-Host ""
& python -m pip install -r requirements.txt --upgrade

if ($LASTEXITCODE -ne 0) {
    Write-Host ""
    Write-Host "ERROR: Failed to install dependencies"
    Write-Host ""
    Write-Host "Try running these commands separately:"
    Write-Host "  pip install --upgrade setuptools wheel"
    Write-Host "  pip install -r requirements.txt"
    Write-Host ""
    Write-Host "See DEPENDENCY_INSTALLATION_ERROR.md for help"
    Read-Host "Press Enter to exit"
    exit 1
}

Write-Host ""
Write-Host "============================================================"
Write-Host "Setup Complete!"
Write-Host "============================================================"
Write-Host ""
Write-Host "To run the application:"
Write-Host "  python main.py"
Write-Host ""
Read-Host "Press Enter to exit"

