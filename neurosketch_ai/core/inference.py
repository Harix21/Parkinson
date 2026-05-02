"""
Inference engine combining ML and CNN predictions.

Performs ensemble prediction and generates confidence scores and model agreement metrics.
"""

import os
import json
import numpy as np
from datetime import datetime
from typing import Dict, Tuple, Optional
from core.ml_model import MLModel
from core.cnn_model import CNNModel
from core.preprocess import ImagePreprocessor
from core.feature_engineering import FeatureExtractor
from utils.logger import logger
from utils.config import (
    ML_WEIGHT, CNN_WEIGHT, CLASS_LABELS, LOG_PREDICTIONS,
    PREDICTION_LOG_FILE
)


class InferenceEngine:
    """Ensemble inference engine combining ML and CNN predictions."""
    
    def __init__(self):
        """Initialize inference engine with both models."""
        self.ml_model = MLModel()
        self.cnn_model = CNNModel()
        
        # Force load pre-trained models
        if not self.ml_model.is_trained:
            self.ml_model._load()
        if not self.cnn_model.is_trained:
            self.cnn_model._load()
        
        logger.info("Inference engine initialized")
    
    def predict_from_image(self, image_path: str, return_intermediate: bool = False) -> Dict:
        """
        Make prediction from image file.
        
        Args:
            image_path (str): Path to image file
            return_intermediate (bool): Return preprocessing and features intermediate results
            
        Returns:
            Dict: Prediction results with confidence and agreement scores
        """
        # Preprocess image
        original, processed_img, edges = ImagePreprocessor.preprocess_pipeline(image_path)
        
        if processed_img is None:
            logger.error(f"Failed to preprocess image: {image_path}")
            return {"error": "Image preprocessing failed"}
        
        # Extract features for ML
        features_dict = FeatureExtractor.extract_all_features(processed_img)
        features_array = FeatureExtractor.features_to_array(features_dict)
        
        # ML Prediction
        try:
            ml_pred, ml_confidence = self.ml_model.predict_single(features_array)
            ml_result = {
                "prediction": int(ml_pred),
                "confidence": float(ml_confidence),
                "class": CLASS_LABELS[ml_pred]
            }
        except Exception as e:
            logger.error(f"ML prediction failed: {e}")
            ml_result = {"error": str(e)}
        
        # CNN Prediction
        try:
            # Prepare image for CNN - ensure it's (224, 224) then add channel dimension
            if len(processed_img.shape) == 3:
                # If already 3D, take first channel or average
                cnn_input = processed_img[:, :, 0]
            else:
                cnn_input = processed_img
            
            # Ensure shape is (224, 224)
            if cnn_input.shape != (224, 224):
                cnn_input = ImagePreprocessor.resize_image(cnn_input, 224)
            
            # Add channel dimension: (224, 224) -> (224, 224, 1)
            cnn_input = np.expand_dims(cnn_input, axis=-1)
            
            cnn_pred, cnn_confidence = self.cnn_model.predict_single(cnn_input)
            cnn_result = {
                "prediction": int(cnn_pred),
                "confidence": float(cnn_confidence),
                "class": CLASS_LABELS[cnn_pred]
            }
        except Exception as e:
            logger.error(f"CNN prediction failed: {e}")
            cnn_result = {"error": str(e)}
        
        # Ensemble prediction
        ensemble_result = self._ensemble_predictions(ml_result, cnn_result)
        
        # Compile results
        result = {
            "ensemble": ensemble_result,
            "ml_model": ml_result,
            "cnn_model": cnn_result,
            "features": features_dict,
            "timestamp": datetime.now().isoformat(),
            "image_path": image_path
        }
        
        if return_intermediate:
            result["intermediate"] = {
                "processed_image_shape": processed_img.shape,
                "edges_shape": edges.shape
            }
        
        # Log prediction
        if LOG_PREDICTIONS:
            self._log_prediction(result)
        
        return result
    
    def predict_from_image_ml_only(self, image_path: str) -> Dict:
        """
        Make prediction from image file using ML model only (for uploaded images).
        
        Args:
            image_path (str): Path to image file
            
        Returns:
            Dict: ML model prediction result only
        """
        # Preprocess image
        original, processed_img, edges = ImagePreprocessor.preprocess_pipeline(image_path)
        
        if processed_img is None:
            logger.error(f"Failed to preprocess image: {image_path}")
            return {"error": "Image preprocessing failed"}
        
        # Extract features for ML
        features_dict = FeatureExtractor.extract_all_features(processed_img)
        features_array = FeatureExtractor.features_to_array(features_dict)
        
        # ML Prediction only
        try:
            ml_pred, ml_confidence = self.ml_model.predict_single(features_array)
            ml_result = {
                "prediction": int(ml_pred),
                "confidence": float(ml_confidence),
                "class": CLASS_LABELS[ml_pred]
            }
        except Exception as e:
            logger.error(f"ML prediction failed: {e}")
            ml_result = {"error": str(e)}
        
        # Compile results (ML model only)
        result = {
            "ml_model": ml_result,
            "features": features_dict,
            "timestamp": datetime.now().isoformat(),
            "image_path": image_path
        }
        
        # Log prediction
        if LOG_PREDICTIONS:
            self._log_prediction(result)
        
        return result
    
    def _ensemble_predictions(self, ml_result: Dict, cnn_result: Dict) -> Dict:
        """
        Combine ML and CNN predictions using weighted ensemble with intelligent disagreement handling.
        
        Args:
            ml_result (Dict): ML model prediction result
            cnn_result (Dict): CNN model prediction result
            
        Returns:
            Dict: Ensemble result
        """
        if "error" in ml_result or "error" in cnn_result:
            # Fallback to available model
            if "error" not in ml_result:
                return {
                    "prediction": ml_result["prediction"],
                    "confidence": ml_result["confidence"],
                    "class": ml_result["class"],
                    "agreement": 100.0,
                    "note": "CNN model error, using ML only"
                }
            elif "error" not in cnn_result:
                return {
                    "prediction": cnn_result["prediction"],
                    "confidence": cnn_result["confidence"],
                    "class": cnn_result["class"],
                    "agreement": 100.0,
                    "note": "ML model error, using CNN only"
                }
            else:
                return {"error": "Both models failed"}
        
        # Extract predictions and confidences
        ml_pred = ml_result["prediction"]
        ml_conf = ml_result["confidence"]
        cnn_pred = cnn_result["prediction"]
        cnn_conf = cnn_result["confidence"]
        
        # Check if models agree on prediction
        models_agree = (ml_pred == cnn_pred)
        
        if models_agree:
            # When models agree: use weighted average of confidences
            ensemble_pred = ml_pred
            ensemble_confidence = (ML_WEIGHT * ml_conf + CNN_WEIGHT * cnn_conf) / (ML_WEIGHT + CNN_WEIGHT)
            # Agreement is high when models agree
            agreement = 100.0
            note = "ML and CNN models agree"
        else:
            # When models disagree: weighted voting based on confidence
            # Higher confidence models get more weight
            ml_weighted_vote = ML_WEIGHT * ml_conf * (1 if ml_pred == 1 else -1)
            cnn_weighted_vote = CNN_WEIGHT * cnn_conf * (1 if cnn_pred == 1 else -1)
            total_vote = ml_weighted_vote + cnn_weighted_vote
            
            # Ensemble prediction goes to class with higher weighted confidence
            ensemble_pred = 1 if total_vote > 0 else 0
            
            # When models disagree, confidence should be reduced
            # It reflects how much the models disagree
            confidence_difference = abs(ml_conf - cnn_conf)
            prediction_conflict = abs(ml_weighted_vote + cnn_weighted_vote)
            
            # Base confidence is the average, reduced by disagreement factor
            base_confidence = (ML_WEIGHT * ml_conf + CNN_WEIGHT * cnn_conf) / (ML_WEIGHT + CNN_WEIGHT)
            
            # Apply disagreement penalty: reduce confidence based on prediction conflict
            # Max conflict = ML_WEIGHT + CNN_WEIGHT (both models max confidence in opposite directions)
            max_conflict = ML_WEIGHT + CNN_WEIGHT
            conflict_penalty = prediction_conflict / max_conflict  # 0 to 1 scale
            
            # Final confidence: reduced by how much models conflict
            # Minimum confidence when models strongly disagree should be ~55-60%
            ensemble_confidence = 0.55 + (0.40 * (1.0 - conflict_penalty))
            
            # Agreement metric: how much consensus is there (0-100%)
            # When models strongly disagree on different predictions with high confidence each, agreement is low
            agreement = (100.0 - (conflict_penalty * 40.0))  # Range: 60% to 100%
            note = "ML and CNN models DISAGREE - confidence reduced to reflect uncertainty"
        
        return {
            "prediction": int(ensemble_pred),
            "confidence": float(ensemble_confidence),
            "class": CLASS_LABELS[ensemble_pred],
            "agreement": float(agreement),
            "note": f"ML and CNN agree" if ml_pred == cnn_pred else f"ML and CNN disagree"
        }
    
    def _log_prediction(self, result: Dict) -> bool:
        """
        Log prediction to JSON file.
        
        Args:
            result (Dict): Prediction result
            
        Returns:
            bool: Success status
        """
        try:
            os.makedirs(os.path.dirname(PREDICTION_LOG_FILE), exist_ok=True)
            
            # Convert numpy types to Python native types for JSON serialization
            def convert_types(obj):
                if isinstance(obj, dict):
                    return {k: convert_types(v) for k, v in obj.items()}
                elif isinstance(obj, (list, tuple)):
                    return [convert_types(item) for item in obj]
                elif isinstance(obj, np.integer):
                    return int(obj)
                elif isinstance(obj, np.floating):
                    return float(obj)
                elif isinstance(obj, np.ndarray):
                    return obj.tolist()
                return obj
            
            result = convert_types(result)
            
            # Load existing logs
            logs = []
            if os.path.exists(PREDICTION_LOG_FILE):
                try:
                    with open(PREDICTION_LOG_FILE, 'r') as f:
                        logs = json.load(f)
                except json.JSONDecodeError:
                    logger.warning(f"Corrupted predictions.json, resetting")
                    logs = []
            
            # Add new log
            logs.append(result)
            
            # Save to temporary file first, then move (atomic write)
            temp_path = PREDICTION_LOG_FILE + '.tmp'
            with open(temp_path, 'w') as f:
                json.dump(logs, f, indent=2)
            
            # Atomic rename
            if os.path.exists(PREDICTION_LOG_FILE):
                os.remove(PREDICTION_LOG_FILE)
            os.rename(temp_path, PREDICTION_LOG_FILE)
            
            logger.info(f"Prediction logged: {PREDICTION_LOG_FILE}")
            return True
        except Exception as e:
            logger.error(f"Error logging prediction: {e}")
            return False
    
    def get_prediction_report(self, result: Dict) -> str:
        """
        Generate human-readable prediction report.
        
        Args:
            result (Dict): Prediction result from predict_from_image()
            
        Returns:
            str: Formatted report
        """
        ensemble = result.get("ensemble", {})
        
        report = f"""
╔══════════════════════════════════════════════════════════════════╗
║             PARKINSON'S DETECTION - ANALYSIS REPORT             ║
╚══════════════════════════════════════════════════════════════════╝

ENSEMBLE PREDICTION (Combined Model)
─────────────────────────────────────
  Result:       {ensemble.get('class', 'N/A')}
  Confidence:   {ensemble.get('confidence', 0):.1%}
  Model Agreement: {ensemble.get('agreement', 0):.1f}%

ML MODEL (Random Forest)
─────────────────────────
  Result:       {result.get('ml_model', {}).get('class', 'N/A')}
  Confidence:   {result.get('ml_model', {}).get('confidence', 0):.1%}

CNN MODEL (Deep Learning)
─────────────────────────
  Result:       {result.get('cnn_model', {}).get('class', 'N/A')}
  Confidence:   {result.get('cnn_model', {}).get('confidence', 0):.1%}

EXTRACTED FEATURES
──────────────────
  Tremor Frequency:    {result.get('features', {}).get('tremor_frequency', 0):.3f}
  Line Smoothness:     {result.get('features', {}).get('line_smoothness', 0):.3f}
  Curvature Variance:  {result.get('features', {}).get('curvature_variance', 0):.3f}
  Drawing Pressure:    {result.get('features', {}).get('drawing_pressure', 0):.3f}
  Stroke Continuity:   {result.get('features', {}).get('stroke_continuity', 0):.3f}
  Fractal Dimension:   {result.get('features', {}).get('fractal_dimension', 0):.3f}

TIMESTAMP: {result.get('timestamp', 'N/A')}
──────────────────────────────────────────────────────────────────
"""
        return report
