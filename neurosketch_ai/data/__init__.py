"""
Initialize data directory.
"""

import os

# Create placeholder files
raw_dir = os.path.join(os.path.dirname(__file__), "raw")
processed_dir = os.path.join(os.path.dirname(__file__), "processed")

os.makedirs(raw_dir, exist_ok=True)
os.makedirs(processed_dir, exist_ok=True)

readme_path = os.path.join(os.path.dirname(__file__), "README_DATA.txt")
if not os.path.exists(readme_path):
    with open(readme_path, 'w') as f:
        f.write("""NeuroSketch AI - Data Directory
================================

Directory Structure:

1. raw/
   - Place your dataset images here
   - Supported formats: PNG, JPG, JPEG, BMP, TIFF
   - Expected subdirectories:
     * healthy/      (images of healthy spiral/wave drawings)
     * parkinsons/   (images of Parkinson's spiral/wave drawings)

2. processed/
   - Preprocessed training data (generated automatically)
   - Contains numpy arrays:
     * X_train.npy  (training images)
     * y_train.npy  (training labels)
     * X_test.npy   (test images)
     * y_test.npy   (test labels)

To use custom dataset:
  1. Organize images in raw/healthy/ and raw/parkinsons/
  2. Run: python main.py --train
  3. The system will preprocess and train on your data

Or generate synthetic data:
  python scripts/generate_synthetic_data.py

This creates demo data for testing without a real dataset.
""")
