"""
Convolutional Neural Network (CNN) model for Parkinson's disease detection.

Uses TensorFlow/Keras to build and train a CNN on preprocessed images.
"""

import os
import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers, models
from tensorflow.keras.optimizers import Adam
from tensorflow.keras.callbacks import EarlyStopping, ReduceLROnPlateau
from typing import Tuple, Optional, Dict
from utils.logger import logger
from utils.config import (
    IMAGE_SIZE, CNN_EPOCHS, CNN_BATCH_SIZE, CNN_VALIDATION_SPLIT,
    CNN_LEARNING_RATE, CNN_DROPOUT_RATE, CNN_MODEL_PATH
)


class CNNModel:
    """CNN model for image-based classification."""
    
    def __init__(self, input_shape: Tuple[int, int, int] = (IMAGE_SIZE, IMAGE_SIZE, 1)):
        """
        Initialize CNN model.
        
        Args:
            input_shape (Tuple): Input image shape
        """
        self.input_shape = input_shape
        self.model = None
        self.is_trained = False
        self.history = None
        self._build_model()
    
    def _build_model(self):
        """Build CNN architecture."""
        self.model = models.Sequential([
            # Block 1
            layers.Conv2D(32, (3, 3), activation='relu', padding='same', input_shape=self.input_shape),
            layers.BatchNormalization(),
            layers.Conv2D(32, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(CNN_DROPOUT_RATE),
            
            # Block 2
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(64, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(CNN_DROPOUT_RATE),
            
            # Block 3
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(128, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(CNN_DROPOUT_RATE),
            
            # Block 4
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.Conv2D(256, (3, 3), activation='relu', padding='same'),
            layers.BatchNormalization(),
            layers.MaxPooling2D((2, 2)),
            layers.Dropout(CNN_DROPOUT_RATE),
            
            # Global Average Pooling
            layers.GlobalAveragePooling2D(),
            
            # Fully connected layers
            layers.Dense(256, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(CNN_DROPOUT_RATE),
            
            layers.Dense(128, activation='relu'),
            layers.BatchNormalization(),
            layers.Dropout(CNN_DROPOUT_RATE / 2),
            
            # Output layer (binary classification)
            layers.Dense(1, activation='sigmoid')
        ])
        
        # Compile
        self.model.compile(
            optimizer=Adam(learning_rate=CNN_LEARNING_RATE),
            loss='binary_crossentropy',
            metrics=['accuracy', keras.metrics.AUC()]
        )
        
        logger.info("CNN model built successfully")
    
    def train(self, X_train: np.ndarray, y_train: np.ndarray,
              X_val: Optional[np.ndarray] = None, y_val: Optional[np.ndarray] = None,
              epochs: int = CNN_EPOCHS, batch_size: int = CNN_BATCH_SIZE) -> Dict:
        """
        Train the CNN model.
        
        Args:
            X_train (np.ndarray): Training images (n, h, w, c)
            y_train (np.ndarray): Training labels
            X_val (np.ndarray): Validation images (optional)
            y_val (np.ndarray): Validation labels (optional)
            epochs (int): Number of epochs
            batch_size (int): Batch size
            
        Returns:
            Dict: Training history
        """
        logger.info(f"Training CNN with {len(X_train)} samples for {epochs} epochs")
        
        # Callbacks
        early_stopping = EarlyStopping(
            monitor='val_loss',
            patience=10,
            restore_best_weights=True
        )
        
        reduce_lr = ReduceLROnPlateau(
            monitor='val_loss',
            factor=0.5,
            patience=5,
            min_lr=1e-6
        )
        
        # Train
        if X_val is None:
            # Split internally
            validation_split = CNN_VALIDATION_SPLIT
            val_data = None
        else:
            validation_split = None
            val_data = (X_val, y_val)
        
        self.history = self.model.fit(
            X_train, y_train,
            epochs=epochs,
            batch_size=batch_size,
            validation_split=validation_split,
            validation_data=val_data,
            callbacks=[early_stopping, reduce_lr],
            verbose=1
        )
        
        self.is_trained = True
        logger.info("CNN training complete")
        
        return {
            "epochs_trained": len(self.history.history['loss']),
            "final_train_loss": float(self.history.history['loss'][-1]),
            "final_val_loss": float(self.history.history['val_loss'][-1]),
            "final_train_acc": float(self.history.history['accuracy'][-1]),
            "final_val_acc": float(self.history.history['val_accuracy'][-1])
        }
    
    def predict(self, X: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Make predictions.
        
        Args:
            X (np.ndarray): Input images
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (predictions, probabilities)
        """
        if not self.is_trained:
            if not self._load():
                logger.error(f"CNN model not trained and could not load from {CNN_MODEL_PATH}")
                raise RuntimeError(f"Model not trained. Call train() first or ensure {CNN_MODEL_PATH} exists.")
        
        # Ensure input is normalized to 0-1
        if X.max() > 1.0:
            X = X / 255.0
        
        probabilities = self.model.predict(X, verbose=0)
        predictions = (probabilities > 0.5).astype(int).flatten()
        
        return predictions, probabilities.flatten()
    
    def predict_single(self, image: np.ndarray, temperature: float = 2.0) -> Tuple[int, float]:
        """
        Predict for a single image with temperature scaling for calibration.
        
        Args:
            image (np.ndarray): Single image (h, w, c)
            temperature (float): Temperature for probability calibration (>1.0 reduces overconfidence)
            
        Returns:
            Tuple[int, float]: (prediction, confidence)
        """
        # Ensure correct shape
        if len(image.shape) == 2:
            image = np.expand_dims(image, axis=-1)
        
        image = np.expand_dims(image, axis=0)
        
        pred, prob = self.predict(image)
        
        # Apply temperature scaling to calibrate overconfident predictions
        # Temperature > 1.0 softens extreme probabilities (0 and 1 are extreme)
        raw_prob = prob[0]
        
        # Convert to log odds for temperature scaling
        # Avoid log(0) and log(1) by clipping
        raw_prob = np.clip(raw_prob, 1e-7, 1 - 1e-7)
        log_odds = np.log(raw_prob / (1 - raw_prob))
        
        # Apply temperature scaling
        scaled_odds = log_odds / temperature
        
        # Convert back to probability
        calibrated_prob = 1.0 / (1.0 + np.exp(-scaled_odds))
        
        # Get confidence based on prediction
        confidence = calibrated_prob if pred[0] == 1 else (1 - calibrated_prob)
        
        return int(pred[0]), float(confidence)
    
    def save(self, path: str = CNN_MODEL_PATH) -> bool:
        """
        Save model to disk.
        
        Args:
            path (str): Path to save model
            
        Returns:
            bool: Success status
        """
        try:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            self.model.save(path)
            logger.info(f"CNN model saved to {path}")
            return True
        except Exception as e:
            logger.error(f"Error saving model: {e}")
            return False
    
    def _load(self, path: str = CNN_MODEL_PATH) -> bool:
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
            
            self.model = keras.models.load_model(path)
            self.is_trained = True
            logger.info(f"CNN model loaded from {path}")
            return True
        except Exception as e:
            logger.error(f"Error loading model: {e}")
            return False
    
    def evaluate(self, X_test: np.ndarray, y_test: np.ndarray) -> dict:
        """
        Evaluate model on test set.
        
        Args:
            X_test (np.ndarray): Test images
            y_test (np.ndarray): Test labels
            
        Returns:
            dict: Evaluation metrics
        """
        loss, accuracy, auc = self.model.evaluate(X_test, y_test, verbose=0)
        
        metrics = {
            "loss": float(loss),
            "accuracy": float(accuracy),
            "auc": float(auc)
        }
        
        logger.info(f"CNN Evaluation - Acc: {accuracy:.3f}, AUC: {auc:.3f}")
        
        return metrics
    
    def get_summary(self) -> str:
        """Get model architecture summary."""
        import io
        from contextlib import redirect_stdout
        
        f = io.StringIO()
        with redirect_stdout(f):
            self.model.summary()
        return f.getvalue()
