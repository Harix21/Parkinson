"""
Training script for CNN model.

Trains deep learning model on preprocessed images.
"""

import os
import sys
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.cnn_model import CNNModel
from utils.logger import logger
from utils.config import PROCESSED_DATA_DIR, CNN_MODEL_PATH


def load_data(split: str = "train"):
    """
    Load preprocessed images from disk.
    
    Args:
        split (str): Dataset split
        
    Returns:
        Tuple: (images, labels)
    """
    X_path = os.path.join(PROCESSED_DATA_DIR, f"X_{split}.npy")
    y_path = os.path.join(PROCESSED_DATA_DIR, f"y_{split}.npy")
    
    if not os.path.exists(X_path):
        logger.error(f"Dataset not found at {X_path}")
        return None, None
    
    X = np.load(X_path)
    y = np.load(y_path)
    
    # Add channel dimension for CNN
    if len(X.shape) == 3:
        X = np.expand_dims(X, axis=-1)
    
    logger.info(f"Loaded {split} dataset: {X.shape}, {y.shape}")
    return X, y


def train_cnn_model():
    """Train CNN model on images."""
    # Load data
    X_train, y_train = load_data("train")
    X_test, y_test = load_data("test")
    
    if X_train is None:
        logger.error("Failed to load training data")
        return
    
    # Train model
    logger.info("Training CNN model...")
    model = CNNModel()
    
    metrics = model.train(X_train, y_train, epochs=50, batch_size=32)
    logger.info(f"Training metrics: {metrics}")
    
    # Evaluate
    eval_metrics = model.evaluate(X_test, y_test)
    logger.info(f"Evaluation metrics: {eval_metrics}")
    
    # Save
    model.save(CNN_MODEL_PATH)
    logger.info("CNN model training complete")


if __name__ == "__main__":
    train_cnn_model()
