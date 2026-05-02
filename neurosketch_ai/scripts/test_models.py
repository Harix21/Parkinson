"""
Test script to verify models are loading correctly.
"""

import os
import sys
import numpy as np

# Add parent directory to path
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

from core.ml_model import MLModel
from core.cnn_model import CNNModel
from core.inference import InferenceEngine
from utils.logger import logger
from utils.config import ML_MODEL_PATH, CNN_MODEL_PATH

def test_models():
    """Test if both models load and work correctly."""
    print("\n" + "="*50)
    print("Testing NeuroSketch AI Models")
    print("="*50 + "\n")
    
    # Check model files exist
    print("✓ Checking model files...")
    ml_exists = os.path.exists(ML_MODEL_PATH)
    cnn_exists = os.path.exists(CNN_MODEL_PATH)
    
    print(f"  ML Model ({ML_MODEL_PATH}): {'✓ EXISTS' if ml_exists else '✗ MISSING'}")
    print(f"  CNN Model ({CNN_MODEL_PATH}): {'✓ EXISTS' if cnn_exists else '✗ MISSING'}")
    
    if not ml_exists or not cnn_exists:
        print("\n✗ ERROR: Models missing! Run training scripts first.")
        return False
    
    # Test ML Model
    print("\n✓ Testing ML Model...")
    try:
        ml_model = MLModel()
        test_features = np.random.randn(1, 10)  # ML model expects 10 features
        pred, conf = ml_model.predict_single(test_features)
        print(f"  ML Model: Prediction={pred}, Confidence={conf:.2f}")
        if ml_model.is_trained:
            print("  ✓ ML Model loaded successfully")
        else:
            print("  ✗ ML Model failed to load")
            return False
    except Exception as e:
        print(f"  ✗ ML Model error: {e}")
        return False
    
    # Test CNN Model
    print("\n✓ Testing CNN Model...")
    try:
        cnn_model = CNNModel()
        test_image = np.random.randn(224, 224, 1)  # CNN expects (h, w, c) shape
        pred, conf = cnn_model.predict_single(test_image)
        print(f"  CNN Model: Prediction={pred}, Confidence={conf:.2f}")
        if cnn_model.is_trained:
            print("  ✓ CNN Model loaded successfully")
        else:
            print("  ✗ CNN Model failed to load")
            return False
    except Exception as e:
        print(f"  ✗ CNN Model error: {e}")
        return False
    
    # Test Inference Engine
    print("\n✓ Testing Inference Engine...")
    try:
        engine = InferenceEngine()
        print("  ✓ Inference Engine initialized")
        
        if engine.ml_model.is_trained and engine.cnn_model.is_trained:
            print("  ✓ Both models loaded in inference engine")
            
            # Test with a sample image if available
            sample_image = "neurosketch_ai/data/test_images/raw/healthy_spiral_001.png"
            if os.path.exists(sample_image):
                print(f"\n  Testing prediction with: {sample_image}")
                result = engine.predict_from_image(sample_image)
                if "error" not in result.get("ensemble", {}):
                    ensemble = result["ensemble"]
                    print(f"  Prediction: {ensemble['class']} ({ensemble['confidence']:.1%})")
                    print(f"  ML Model: {result['ml_model'].get('class', 'Error')}")
                    print(f"  CNN Model: {result['cnn_model'].get('class', 'Error')}")
                    print("  ✓ Prediction successful")
                else:
                    print(f"  ✗ Prediction failed: {result.get('ensemble', {}).get('error')}")
            else:
                print(f"  ! Sample image not found at {sample_image}")
        else:
            print("  ✗ One or more models not loaded in inference engine")
            print(f"    ML Model: {engine.ml_model.is_trained}")
            print(f"    CNN Model: {engine.cnn_model.is_trained}")
            return False
    except Exception as e:
        print(f"  ✗ Inference Engine error: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # Test predictions.json
    print("\n✓ Checking predictions.json...")
    pred_file = "logs/predictions.json"
    if os.path.exists(pred_file):
        try:
            import json
            with open(pred_file, 'r') as f:
                data = json.load(f)
            print(f"  ✓ predictions.json is valid JSON ({len(data)} entries)")
        except json.JSONDecodeError as e:
            print(f"  ✗ predictions.json is corrupted: {e}")
            print("  Resetting predictions.json...")
            with open(pred_file, 'w') as f:
                json.dump([], f)
            print("  ✓ predictions.json reset")
    else:
        print("  ! predictions.json not found, it will be created on first prediction")
    
    print("\n" + "="*50)
    print("✓ All models loaded successfully!")
    print("="*50 + "\n")
    return True

if __name__ == "__main__":
    success = test_models()
    sys.exit(0 if success else 1)
