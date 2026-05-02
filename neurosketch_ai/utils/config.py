"""
Configuration settings for NeuroSketch AI.

This module contains all configurable parameters for the application.
"""

import os

# ==================== IMAGE PREPROCESSING ====================
IMAGE_SIZE = 224
GRAYSCALE = True
GAUSSIAN_BLUR_KERNEL = (5, 5)
GAUSSIAN_BLUR_SIGMA = 1.0
CANNY_THRESHOLD_LOW = 50
CANNY_THRESHOLD_HIGH = 150
ADAPTIVE_THRESHOLD_BLOCK_SIZE = 11
ADAPTIVE_THRESHOLD_CONSTANT = 2

# ==================== FEATURE ENGINEERING ====================
EXTRACT_TREMOR_FEATURES = True
EXTRACT_CURVATURE_FEATURES = True
EXTRACT_STROKE_FEATURES = True
FRACTAL_DIMENSION_ITERATIONS = 10

# ==================== MODEL PATHS ====================
MODEL_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
ML_MODEL_PATH = os.path.join(MODEL_DIR, "ml_model.pkl")
CNN_MODEL_PATH = os.path.join(MODEL_DIR, "cnn_model.h5")

# ==================== CNN TRAINING ====================
CNN_EPOCHS = 50
CNN_BATCH_SIZE = 32
CNN_VALIDATION_SPLIT = 0.2
CNN_LEARNING_RATE = 0.001
CNN_DROPOUT_RATE = 0.5

# ==================== ML TRAINING ====================
ML_TEST_SIZE = 0.2
ML_RANDOM_STATE = 42
ML_MODEL_TYPE = "RandomForest"  # Options: "RandomForest", "SVM"

# ==================== INFERENCE ====================
ML_WEIGHT = 0.4  # Weight for ML model in ensemble
CNN_WEIGHT = 0.6  # Weight for CNN model in ensemble
CONFIDENCE_THRESHOLD = 0.5

# ==================== DATA ====================
DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")
RAW_DATA_DIR = os.path.join(DATA_DIR, "raw")
PROCESSED_DATA_DIR = os.path.join(DATA_DIR, "processed")

# ==================== SYNTHETIC DATA ====================
SYNTHETIC_SAMPLES_PER_CLASS = 1000
SYNTHETIC_IMAGE_SIZE = (224, 224)
SPIRAL_NOISE_LEVEL = 0.1

# ==================== LOGGING ====================
LOG_DIR = "logs"
LOG_PREDICTIONS = True
PREDICTION_LOG_FILE = os.path.join(LOG_DIR, "predictions.json")

# ==================== GUI ====================
GUI_WINDOW_WIDTH = 900
GUI_WINDOW_HEIGHT = 700
GUI_THEME_COLOR = "#2E3440"
GUI_ACCENT_COLOR = "#88C0D0"

# ==================== LABELS ====================
CLASS_LABELS = {0: "Healthy", 1: "Parkinson's Disease"}
CLASS_NAMES = ["healthy", "parkinsons"]
