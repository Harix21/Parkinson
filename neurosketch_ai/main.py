"""
NeuroSketch AI - Parkinson's Disease Detection System

Main entry point for the application.
Supports both GUI and CLI modes.
"""

import sys
import os
import argparse
from pathlib import Path

# Add project root to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.logger import logger
from core.inference import InferenceEngine


def main_gui():
    """Launch GUI application."""
    logger.info("Launching GUI mode...")
    from app.gui import main
    main()


def main_cli(image_path: str, output_json: bool = False):
    """
    Run in CLI mode for single image prediction.
    
    Args:
        image_path (str): Path to input image
        output_json (bool): Save result as JSON
    """
    logger.info(f"Running CLI mode for: {image_path}")
    
    # Check if file exists
    if not os.path.exists(image_path):
        logger.error(f"Image file not found: {image_path}")
        print(f"ERROR: Image file not found: {image_path}")
        return
    
    # Run inference
    engine = InferenceEngine()
    result = engine.predict_from_image(image_path)
    
    # Display report
    if "error" in result:
        print(f"ERROR: {result['error']}")
    else:
        report = engine.get_prediction_report(result)
        print(report)
        
        # Optionally save JSON
        if output_json:
            import json
            json_path = os.path.splitext(image_path)[0] + "_prediction.json"
            with open(json_path, 'w') as f:
                # Remove numpy types for JSON serialization
                result_clean = {
                    k: v for k, v in result.items() 
                    if k not in ["intermediate"]
                }
                json.dump(result_clean, f, indent=2)
            print(f"\nResult saved to: {json_path}")


def main_train():
    """Train models from scratch."""
    logger.info("Training mode initiated")
    
    print("=" * 60)
    print("NEUROSKETCH AI - MODEL TRAINING")
    print("=" * 60)
    
    # Step 1: Generate synthetic data
    print("\n[1/3] Generating synthetic dataset...")
    try:
        from scripts.generate_synthetic_data import SyntheticDataGenerator
        
        generator = SyntheticDataGenerator()
        X_train, y_train = generator.generate_dataset(num_samples=1000)
        generator.save_dataset(X_train, y_train, split="train")
        
        X_test, y_test = generator.generate_dataset(num_samples=200)
        generator.save_dataset(X_test, y_test, split="test")
        
        print("✓ Synthetic dataset generated")
    except Exception as e:
        logger.error(f"Failed to generate dataset: {e}")
        print(f"✗ Error: {e}")
        return
    
    # Step 2: Train ML model
    print("\n[2/3] Training classical ML model...")
    try:
        from scripts.train_ml import train_ml_model
        train_ml_model()
        print("✓ ML model trained")
    except Exception as e:
        logger.error(f"Failed to train ML model: {e}")
        print(f"✗ Error: {e}")
    
    # Step 3: Train CNN model
    print("\n[3/3] Training deep learning model...")
    try:
        from scripts.train_cnn import train_cnn_model
        train_cnn_model()
        print("✓ CNN model trained")
    except Exception as e:
        logger.error(f"Failed to train CNN model: {e}")
        print(f"✗ Error: {e}")
    
    print("\n" + "=" * 60)
    print("Training complete!")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="NeuroSketch AI - Parkinson's Disease Detection System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py                          # Launch GUI
  python main.py --image sample.png       # Predict from CLI
  python main.py --image sample.png -j    # Save result as JSON
  python main.py --train                  # Train models from scratch
        """
    )
    
    parser.add_argument(
        "--image",
        type=str,
        help="Path to image for prediction (CLI mode)"
    )
    
    parser.add_argument(
        "-j", "--json",
        action="store_true",
        help="Save prediction result as JSON"
    )
    
    parser.add_argument(
        "--train",
        action="store_true",
        help="Train models from scratch"
    )
    
    parser.add_argument(
        "--gui",
        action="store_true",
        help="Launch GUI mode (default if no other options)"
    )
    
    args = parser.parse_args()
    
    try:
        if args.train:
            main_train()
        elif args.image:
            main_cli(args.image, args.json)
        else:
            # Default to GUI mode
            main_gui()
    except KeyboardInterrupt:
        logger.info("Application interrupted by user")
        print("\nApplication terminated by user")
    except Exception as e:
        logger.error(f"Unexpected error: {e}", exc_info=True)
        print(f"ERROR: {e}")
        sys.exit(1)
