"""
Classical Machine Learning model for Parkinson's disease detection.

Uses RandomForest or SVM on extracted features.
"""

import os
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from typing import Tuple, Optional
from utils.logger import logger
from utils.config import ML_MODEL_TYPE, ML_TEST_SIZE, ML_RANDOM_STATE, ML_MODEL_PATH


class MLModel:
    """Classical ML model wrapper."""
    
    def __init__(self, model_type: str = ML_MODEL_TYPE):
        """
        Initialize ML model.
        
        Args:
            model_type (str): "RandomForest" or "SVM"
        """
        self.model_type = model_type
        self.model = None
        self.scaler = StandardScaler()
        self.is_trained = False
        self._initialize_model()
    
    def _initialize_model(self):
        """Initialize the underlying ML model."""
        if self.model_type == "RandomForest":
            self.model = RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                random_state=ML_RANDOM_STATE,
                n_jobs=-1
            )
        elif self.model_type == "SVM":
            self.model = SVC(
                kernel='rbf',
                C=1.0,
                gamma='scale',
                probability=True,
                random_state=ML_RANDOM_STATE
            )
        else:
            raise ValueError(f"Unknown model type: {self.model_type}")
        
        logger.info(f"Initialized {self.model_type} model")
    
    def train(self, X: np.ndarray, y: np.ndarray, validation_split: float = 0.2) -> dict:
        """
        Train the ML model.
        
        Args:
            X (np.ndarray): Feature matrix (n_samples, n_features)
            y (np.ndarray): Labels (0 = Healthy, 1 = Parkinson's)
            validation_split (float): Fraction for validation
            
        Returns:
            dict: Training metrics
        """
        logger.info(f"Training {self.model_type} model with {len(X)} samples")
        
        # Split data
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=validation_split, random_state=ML_RANDOM_STATE, stratify=y
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_val_scaled = self.scaler.transform(X_val)
        
        # Train
        self.model.fit(X_train_scaled, y_train)
        
        # Evaluate
        train_score = self.model.score(X_train_scaled, y_train)
        val_score = self.model.score(X_val_scaled, y_val)
        
        self.is_trained = True
        
        metrics = {
            "train_accuracy": train_score,
            "validation_accuracy": val_score,
            "n_samples": len(X),
            "n_features": X.shape[1]
        }
        
        logger.info(f"Training complete - Train Acc: {train_score:.3f}, Val Acc: {val_score:.3f}")
        
        return metrics
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions.
        
        Args:
            X (np.ndarray): Feature matrix
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (predictions, probabilities)
        """
        if not self.is_trained:
            if not self._load():
                logger.error(f"ML model not trained and could not load from {ML_MODEL_PATH}")
                raise RuntimeError(f"Model not trained. Call train() first or ensure {ML_MODEL_PATH} exists.")
        
        X_scaled = self.scaler.transform(X)
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)
        
        return predictions, probabilities
    
    def predict_single(self, features: np.ndarray, temperature: float = 1.5) -> Tuple[int, float]:
        """
        Predict for a single sample with temperature scaling for calibration.
        
        Args:
            features (np.ndarray): Single feature vector
            temperature (float): Temperature for probability calibration (>1.0 reduces overconfidence)
            
        Returns:
            Tuple[int, float]: (prediction, confidence)
        """
        features = features.reshape(1, -1)
        pred, prob = self.predict(features)
        
        # Get probabilities for both classes
        prob_class0 = prob[0][0]
        prob_class1 = prob[0][1]
        
        # Apply temperature scaling to calibrate overconfident predictions
        # Convert to log odds for temperature scaling
        prob_class1 = np.clip(prob_class1, 1e-7, 1 - 1e-7)
        log_odds = np.log(prob_class1 / (1 - prob_class1))
        
        # Apply temperature scaling
        scaled_odds = log_odds / temperature
        
        # Convert back to probability
        calibrated_prob_class1 = 1.0 / (1.0 + np.exp(-scaled_odds))
        calibrated_prob_class0 = 1.0 - calibrated_prob_class1
        
        # Get confidence for predicted class
        if pred[0] == 1:
            confidence = calibrated_prob_class1
        else:
            confidence = calibrated_prob_class0
        
        return int(pred[0]), float(confidence)
    
    def save(self, path: str = ML_MODEL_PATH) -> bool:
        """
        Save model to disk.
        
        Args:
            path (str): Path to save model
            
        Returns:
            bool: Success status
        """
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            
            with open(path, 'wb') as f:
                pickle.dump({
                    'model': self.model,
                    'scaler': self.scaler,
                    'model_type': self.model_type
                }, f)
            
            logger.info(f"ML model saved to {path}")
            return True
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            return False
    
    def _load(self, path: str = ML_MODEL_PATH) -> bool:
        """
        Load model from disk.
        
        Args:
            path (str): Path to load model
            
        Returns:
            bool: Success status
        """
        try:
            if not os.path.exists(path):
                logger.warning(f"Model not found at {path}")
                return False
            
            with open(path, 'rb') as f:
                data = pickle.load(f)
                self.model = data['model']
                self.scaler = data['scaler']
                self.model_type = data['model_type']
            
            self.is_trained = True
            logger.info(f"ML model loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model on test set.
        
        Args:
            X_test (np.ndarray): Test features
            y_test (np.ndarray): Test labels
            
        Returns:
            dict: Evaluation metrics
        """
        from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
        
        X_scaled = self.scaler.transform(X_test)
        predictions = self.model.predict(X_scaled)
        probabilities = self.model.predict_proba(X_scaled)[:, 1]
        
        metrics = {
            "accuracy": accuracy_score(y_test, predictions),
            "precision": precision_score(y_test, predictions, zero_division=0),
            "recall": recall_score(y_test, predictions, zero_division=0),
            "f1": f1_score(y_test, predictions, zero_division=0),
            "roc_auc": roc_auc_score(y_test, probabilities)
        }
        
        logger.info(f"Evaluation - Acc: {metrics['accuracy']:.3f}, F1: {metrics['f1']:.3f}")
        
        return metrics
