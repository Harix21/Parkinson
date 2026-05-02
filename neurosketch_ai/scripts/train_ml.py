"""
Training script for classical ML model.

Trains RandomForest or SVM on extracted features from preprocessed images.
"""

import os
import sys
import numpy as np
from typing import Tuple

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.ml_model import MLModel
from core.preprocess import ImagePreprocessor
from core.feature_engineering import FeatureExtractor
from utils.logger import logger
from utils.config import PROCESSED_DATA_DIR, ML_MODEL_PATH


def load_preprocessed_data(split: str = "train") -> Tuple[np.ndarray, np.ndarray]:
    """
    Load preprocessed images from disk.
    
    Args:
        split (str): Dataset split
        
    Returns:
        Tuple[np.ndarray, np.ndarray]: (images, labels)
    """
    X_path = os.path.join(PROCESSED_DATA_DIR, f"X_{split}.npy")
    y_path = os.path.join(PROCESSED_DATA_DIR, f"y_{split}.npy")
    
    if not os.path.exists(X_path):
        logger.error(f"Dataset not found at {X_path}")
        return None, None
    
    X = np.load(X_path)
    y = np.load(y_path)
    
    logger.info(f"Loaded {split} dataset: {X.shape}, {y.shape}")
    return X, y


def extract_features_batch(images: np.ndarray) -> np.ndarray:
    """
    Extract features from batch of images.
    
    Args:
        images (np.ndarray): Batch of images
        
    Returns:
        np.ndarray: Feature matrix
    """
    logger.info(f"Extracting features from {len(images)} images")
    
    features = []
    for i, img in enumerate(images):
        if i % 100 == 0:
            logger.info(f"Processing image {i}/{len(images)}")
        
        feature_dict = FeatureExtractor.extract_all_features(img)
        feature_array = FeatureExtractor.features_to_array(feature_dict)
        features.append(feature_array)
    
    return np.array(features)


def train_ml_model():
    """Train ML model on features."""
    # Load data
    X_train, y_train = load_preprocessed_data("train")
    X_test, y_test = load_preprocessed_data("test")
    
    if X_train is None:
        logger.error("Failed to load training data")
        return
    
    # Extract features
    X_train_features = extract_features_batch(X_train)
    X_test_features = extract_features_batch(X_test)
    
    # Train model
    logger.info("Training ML model...")
    model = MLModel()
    metrics = model.train(X_train_features, y_train)
    
    logger.info(f"Training metrics: {metrics}")
    
    # Evaluate
    eval_metrics = model.evaluate(X_test_features, y_test)
    logger.info(f"Evaluation metrics: {eval_metrics}")
    
    # Save
    model.save(ML_MODEL_PATH)
    logger.info("ML model training complete")


if __name__ == "__main__":
    train_ml_model()
