"""
Model evaluation and metrics reporting script.

Evaluates trained models on test set and generates detailed performance report.
"""

import os
import sys
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.ml_model import MLModel
from core.cnn_model import CNNModel
from core.preprocess import ImagePreprocessor
from core.feature_engineering import FeatureExtractor
from core.inference import InferenceEngine
from utils.logger import logger
from utils.config import PROCESSED_DATA_DIR
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score, roc_curve
import matplotlib.pyplot as plt


def load_test_data():
    """Load test dataset."""
    X_path = os.path.join(PROCESSED_DATA_DIR, "X_test.npy")
    y_path = os.path.join(PROCESSED_DATA_DIR, "y_test.npy")
    
    if not os.path.exists(X_path):
        logger.error("Test dataset not found")
        return None, None
    
    X = np.load(X_path)
    y = np.load(y_path)
    
    return X, y


def evaluate_ml_model(X_test, y_test):
    """Evaluate classical ML model."""
    print("\n" + "="*60)
    print("CLASSICAL ML MODEL EVALUATION")
    print("="*60)
    
    ml_model = MLModel()
    
    # Extract features
    print("Extracting features...")
    features_list = []
    for i, img in enumerate(X_test):
        if i % 50 == 0:
            print(f"  Processing image {i}/{len(X_test)}")
        features_dict = FeatureExtractor.extract_all_features(img)
        features_array = FeatureExtractor.features_to_array(features_dict)
        features_list.append(features_array)
    
    X_features = np.array(features_list)
    
    # Evaluate
    metrics = ml_model.evaluate(X_features, y_test)
    
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    return metrics


def evaluate_cnn_model(X_test, y_test):
    """Evaluate CNN model."""
    print("\n" + "="*60)
    print("CNN MODEL EVALUATION")
    print("="*60)
    
    cnn_model = CNNModel()
    
    # Add channel dimension
    if len(X_test.shape) == 3:
        X_test = np.expand_dims(X_test, axis=-1)
    
    # Evaluate
    metrics = cnn_model.evaluate(X_test, y_test)
    
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    return metrics


def evaluate_ensemble(X_test, y_test):
    """Evaluate ensemble system."""
    print("\n" + "="*60)
    print("ENSEMBLE SYSTEM EVALUATION")
    print("="*60)
    
    ml_model = MLModel()
    cnn_model = CNNModel()
    
    predictions = []
    probabilities = []
    
    # Get predictions
    print("Generating ensemble predictions...")
    for i, img in enumerate(X_test):
        if i % 50 == 0:
            print(f"  Processing image {i}/{len(X_test)}")
        
        # ML prediction
        features_dict = FeatureExtractor.extract_all_features(img)
        features_array = FeatureExtractor.features_to_array(features_dict)
        ml_pred, ml_prob = ml_model.predict_single(features_array)
        
        # CNN prediction
        cnn_input = img.reshape(224, 224, 1)
        cnn_pred, cnn_prob = cnn_model.predict_single(cnn_input)
        
        # Ensemble
        from utils.config import ML_WEIGHT, CNN_WEIGHT
        ensemble_confidence = (ML_WEIGHT * ml_prob + CNN_WEIGHT * cnn_prob) / (ML_WEIGHT + CNN_WEIGHT)
        
        if ml_pred == cnn_pred:
            ensemble_pred = ml_pred
        else:
            ml_vote = ML_WEIGHT * (1 if ml_pred == 1 else 0)
            cnn_vote = CNN_WEIGHT * (1 if cnn_pred == 1 else 0)
            ensemble_pred = 1 if (ml_vote + cnn_vote) > (ML_WEIGHT + CNN_WEIGHT) / 2 else 0
        
        predictions.append(ensemble_pred)
        probabilities.append(ensemble_confidence)
    
    predictions = np.array(predictions)
    probabilities = np.array(probabilities)
    
    # Calculate metrics
    from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
    
    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(y_test, predictions, zero_division=0)
    recall = recall_score(y_test, predictions, zero_division=0)
    f1 = f1_score(y_test, predictions, zero_division=0)
    auc = roc_auc_score(y_test, probabilities)
    
    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "auc": auc
    }
    
    print("\nMetrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value:.4f}")
    
    # Confusion matrix
    cm = confusion_matrix(y_test, predictions)
    print("\nConfusion Matrix:")
    print(f"  TN: {cm[0,0]}, FP: {cm[0,1]}")
    print(f"  FN: {cm[1,0]}, TP: {cm[1,1]}")
    
    # Classification report
    print("\nClassification Report:")
    print(classification_report(y_test, predictions, target_names=["Healthy", "Parkinson's"]))
    
    return metrics, predictions, probabilities


def main():
    """Run evaluation."""
    print("\n" + "="*60)
    print("NEUROSKETCH AI - MODEL EVALUATION")
    print("="*60)
    
    # Load data
    print("\nLoading test dataset...")
    X_test, y_test = load_test_data()
    
    if X_test is None:
        print("ERROR: Test dataset not found. Please run training first.")
        return
    
    print(f"Test set size: {len(X_test)}")
    print(f"Class distribution: Healthy={np.sum(y_test==0)}, Parkinson's={np.sum(y_test==1)}")
    
    # Evaluate models
    try:
        ml_metrics = evaluate_ml_model(X_test, y_test)
    except Exception as e:
        print(f"ERROR evaluating ML model: {e}")
    
    try:
        cnn_metrics = evaluate_cnn_model(X_test, y_test)
    except Exception as e:
        print(f"ERROR evaluating CNN model: {e}")
    
    try:
        ensemble_metrics, predictions, probabilities = evaluate_ensemble(X_test, y_test)
    except Exception as e:
        print(f"ERROR evaluating ensemble: {e}")
    
    print("\n" + "="*60)
    print("EVALUATION COMPLETE")
    print("="*60 + "\n")


if __name__ == "__main__":
    main()
