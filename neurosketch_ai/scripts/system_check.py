"""
System information and diagnostics script.

Checks environment setup and displays system information.
"""

import sys
import os
import platform

print("\n" + "="*60)
print("NEUROSKETCH AI - SYSTEM DIAGNOSTICS")
print("="*60)

# Python Version
print("\n1. PYTHON ENVIRONMENT")
print("-" * 40)
print(f"Python Version: {sys.version}")
print(f"Python Executable: {sys.executable}")
print(f"Platform: {platform.platform()}")

# Check required packages
print("\n2. REQUIRED PACKAGES")
print("-" * 40)

packages = {
    'numpy': 'NumPy',
    'cv2': 'OpenCV',
    'sklearn': 'Scikit-learn',
    'tensorflow': 'TensorFlow',
    'keras': 'Keras',
    'PIL': 'Pillow',
    'scipy': 'SciPy',
    'matplotlib': 'Matplotlib',
}

for module, name in packages.items():
    try:
        mod = __import__(module)
        version = getattr(mod, '__version__', 'Unknown')
        print(f"✓ {name:20s} {version}")
    except ImportError:
        print(f"✗ {name:20s} NOT INSTALLED")

# Check directories
print("\n3. PROJECT DIRECTORIES")
print("-" * 40)

dirs = [
    'models',
    'data',
    'logs',
    'app',
    'core',
    'scripts',
    'utils',
]

for directory in dirs:
    if os.path.exists(directory):
        print(f"✓ {directory:20s} exists")
    else:
        print(f"✗ {directory:20s} missing")

# Check files
print("\n4. REQUIRED FILES")
print("-" * 40)

files = [
    'main.py',
    'requirements.txt',
    'README.md',
    'utils/config.py',
    'utils/logger.py',
    'core/preprocess.py',
    'core/feature_engineering.py',
    'core/ml_model.py',
    'core/cnn_model.py',
    'core/inference.py',
    'app/gui.py',
]

for filepath in files:
    if os.path.exists(filepath):
        size = os.path.getsize(filepath)
        print(f"✓ {filepath:40s} ({size:,} bytes)")
    else:
        print(f"✗ {filepath:40s} missing")

# Check models
print("\n5. TRAINED MODELS")
print("-" * 40)

models = [
    ('models/ml_model.pkl', 'ML Model'),
    ('models/cnn_model.h5', 'CNN Model'),
]

models_found = 0
for model_path, model_name in models:
    if os.path.exists(model_path):
        size = os.path.getsize(model_path) / (1024*1024)
        print(f"✓ {model_name:20s} ({size:.1f} MB)")
        models_found += 1
    else:
        print(f"✗ {model_name:20s} not trained")

if models_found == 0:
    print("\nModels not found. Run: python main.py --train")

# Memory
print("\n6. SYSTEM RESOURCES")
print("-" * 40)

try:
    import psutil
    memory = psutil.virtual_memory()
    print(f"RAM Available: {memory.available / (1024**3):.1f} GB")
    print(f"RAM Used: {memory.used / (1024**3):.1f} GB")
    print(f"RAM Total: {memory.total / (1024**3):.1f} GB")
    
    if memory.available / (1024**3) < 2:
        print("⚠️  WARNING: Low memory available")
except:
    print("System monitoring not available")

# Summary
print("\n" + "="*60)
print("DIAGNOSTICS COMPLETE")
print("="*60)

print("""
Next steps:
1. If all packages are installed, run: python main.py --train
2. Then launch: python main.py
3. For more help, see QUICKSTART.md or README.md
""")
