"""
Quick start examples for NeuroSketch AI.

Demonstrates various usage patterns.
"""

import os
import sys

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.inference import InferenceEngine
from core.preprocess import ImagePreprocessor
from core.feature_engineering import FeatureExtractor
import json


def example_1_basic_prediction():
    """Example 1: Basic prediction from image."""
    print("\n" + "="*60)
    print("EXAMPLE 1: Basic Prediction")
    print("="*60)
    
    engine = InferenceEngine()
    
    # Replace with your image path
    image_path = "sample_drawing.png"
    
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        print("Please provide a valid image path")
        return
    
    result = engine.predict_from_image(image_path)
    
    # Display report
    report = engine.get_prediction_report(result)
    print(report)


def example_2_feature_extraction():
    """Example 2: Extract and inspect features."""
    print("\n" + "="*60)
    print("EXAMPLE 2: Feature Extraction")
    print("="*60)
    
    image_path = "sample_drawing.png"
    
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    # Preprocess
    original, processed, edges = ImagePreprocessor.preprocess_pipeline(image_path)
    
    if processed is None:
        print("Failed to preprocess image")
        return
    
    # Extract features
    features = FeatureExtractor.extract_all_features(processed)
    
    print("\nExtracted Features:")
    print("-" * 40)
    for feature_name, value in features.items():
        print(f"  {feature_name:20s}: {value:.4f}")
    
    print("\nFeature Interpretation:")
    print("-" * 40)
    if features["tremor_frequency"] > 0.3:
        print("  ⚠️ High tremor frequency detected")
    else:
        print("  ✓ Normal tremor frequency")
    
    if features["line_smoothness"] > 0.8:
        print("  ✓ Smooth line drawing")
    else:
        print("  ⚠️ Irregular line drawing")
    
    if features["stroke_continuity"] > 0.9:
        print("  ✓ Continuous stroke")
    else:
        print("  ⚠️ Fragmented stroke")


def example_3_batch_processing():
    """Example 3: Batch process multiple images."""
    print("\n" + "="*60)
    print("EXAMPLE 3: Batch Processing")
    print("="*60)
    
    engine = InferenceEngine()
    
    # Find all PNG files in current directory
    image_files = [f for f in os.listdir(".") if f.endswith((".png", ".jpg", ".jpeg"))]
    
    if not image_files:
        print("No image files found in current directory")
        return
    
    results = []
    
    print(f"\nProcessing {len(image_files)} images...")
    print("-" * 40)
    
    for i, image_file in enumerate(image_files, 1):
        print(f"\n[{i}/{len(image_files)}] Processing: {image_file}")
        
        try:
            result = engine.predict_from_image(image_file)
            
            if "error" not in result:
                prediction = result["ensemble"]["class"]
                confidence = result["ensemble"]["confidence"]
                print(f"  ✓ {prediction} ({confidence:.1%})")
                results.append({
                    "file": image_file,
                    "prediction": prediction,
                    "confidence": confidence
                })
            else:
                print(f"  ✗ Error: {result['error']}")
        except Exception as e:
            print(f"  ✗ Exception: {e}")
    
    # Summary
    print("\n" + "="*60)
    print("BATCH PROCESSING SUMMARY")
    print("="*60)
    print(f"Total processed: {len(results)}")
    
    if results:
        healthy = sum(1 for r in results if r["prediction"] == "Healthy")
        parkinsons = sum(1 for r in results if r["prediction"] == "Parkinson's Disease")
        
        print(f"Healthy: {healthy}")
        print(f"Parkinson's: {parkinsons}")
        
        # Save summary
        with open("batch_results.json", "w") as f:
            json.dump(results, f, indent=2)
        print(f"\nResults saved to: batch_results.json")


def example_4_confidence_analysis():
    """Example 4: Analyze confidence scores across features."""
    print("\n" + "="*60)
    print("EXAMPLE 4: Confidence Analysis")
    print("="*60)
    
    engine = InferenceEngine()
    
    image_path = "sample_drawing.png"
    
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    result = engine.predict_from_image(image_path)
    
    if "error" in result:
        print(f"Error: {result['error']}")
        return
    
    ensemble = result["ensemble"]
    ml_model = result["ml_model"]
    cnn_model = result["cnn_model"]
    
    print("\nModel Confidence Comparison:")
    print("-" * 40)
    print(f"ML Model:        {ml_model['class']:20s} ({ml_model['confidence']:.1%})")
    print(f"CNN Model:       {cnn_model['class']:20s} ({cnn_model['confidence']:.1%})")
    print(f"Ensemble:        {ensemble['class']:20s} ({ensemble['confidence']:.1%})")
    
    print(f"\nModel Agreement: {ensemble['agreement']:.1f}%")
    
    if ensemble['agreement'] >= 95:
        print("✓ High agreement - predictions reliable")
    elif ensemble['agreement'] >= 80:
        print("⚠️ Moderate agreement - review recommended")
    else:
        print("✗ Low agreement - high uncertainty")
    
    print(f"\nNote: {ensemble.get('note', 'N/A')}")


def example_5_feature_importance():
    """Example 5: Understand feature importance for decision."""
    print("\n" + "="*60)
    print("EXAMPLE 5: Feature Analysis for Decision Making")
    print("="*60)
    
    image_path = "sample_drawing.png"
    
    if not os.path.exists(image_path):
        print(f"Image not found: {image_path}")
        return
    
    # Preprocess and extract features
    _, processed, _ = ImagePreprocessor.preprocess_pipeline(image_path)
    
    if processed is None:
        return
    
    features = FeatureExtractor.extract_all_features(processed)
    
    # Calculate risk factors
    risk_factors = {}
    
    if features["tremor_frequency"] > 0.2:
        risk_factors["high_tremor"] = features["tremor_frequency"]
    
    if features["line_smoothness"] < 0.7:
        risk_factors["irregular_lines"] = 1 - features["line_smoothness"]
    
    if features["curvature_variance"] > 0.3:
        risk_factors["abnormal_curvature"] = features["curvature_variance"]
    
    if features["stroke_continuity"] < 0.85:
        risk_factors["fragmented_stroke"] = 1 - features["stroke_continuity"]
    
    print("\nDetected Risk Factors:")
    print("-" * 40)
    
    if risk_factors:
        for factor, score in sorted(risk_factors.items(), key=lambda x: x[1], reverse=True):
            print(f"  • {factor:25s}: {score:.2f}")
    else:
        print("  No significant risk factors detected")
    
    print("\nFeature-based Clinical Indicators:")
    print("-" * 40)
    
    indicators = {
        "Motor Control": features["line_smoothness"],
        "Tremor Level": 1 - features["tremor_frequency"],
        "Movement Consistency": features["stroke_continuity"],
        "Pressure Stability": 1 - features["std_intensity"],
    }
    
    for indicator, value in indicators.items():
        status = "✓ Normal" if value > 0.7 else "⚠️ Abnormal" if value > 0.5 else "✗ Severe"
        print(f"  {indicator:25s}: {value:.2f} {status}")


def main():
    """Run examples."""
    print("\n" + "="*60)
    print("NEUROSKETCH AI - USAGE EXAMPLES")
    print("="*60)
    
    print("""
Choose an example to run:
1. Basic Prediction
2. Feature Extraction
3. Batch Processing
4. Confidence Analysis
5. Feature Importance
0. Exit
    """)
    
    while True:
        choice = input("Enter your choice (0-5): ").strip()
        
        if choice == "0":
            print("Exiting...")
            break
        elif choice == "1":
            example_1_basic_prediction()
        elif choice == "2":
            example_2_feature_extraction()
        elif choice == "3":
            example_3_batch_processing()
        elif choice == "4":
            example_4_confidence_analysis()
        elif choice == "5":
            example_5_feature_importance()
        else:
            print("Invalid choice. Please try again.")


if __name__ == "__main__":
    main()
