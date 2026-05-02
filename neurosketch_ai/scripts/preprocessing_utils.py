"""
Utility for batch image preprocessing and visualization.

Preprocesses multiple images and creates visualization comparisons.
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt

# Add project root
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from core.preprocess import ImagePreprocessor


def preprocess_directory(directory: str, output_dir: str = "processed_images"):
    """
    Preprocess all images in a directory.
    
    Args:
        directory (str): Input directory with images
        output_dir (str): Output directory for processed images
    """
    os.makedirs(output_dir, exist_ok=True)
    
    image_files = [f for f in os.listdir(directory) if f.lower().endswith(('.png', '.jpg', '.jpeg', '.bmp'))]
    
    print(f"Found {len(image_files)} images in {directory}")
    
    for i, filename in enumerate(image_files, 1):
        image_path = os.path.join(directory, filename)
        
        print(f"\n[{i}/{len(image_files)}] Processing: {filename}")
        
        try:
            original, processed, edges = ImagePreprocessor.preprocess_pipeline(image_path)
            
            # Save processed images
            output_name = os.path.splitext(filename)[0]
            
            processed_255 = (processed * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(output_dir, f"{output_name}_processed.png"), processed_255)
            
            edges_255 = (edges * 255).astype(np.uint8)
            cv2.imwrite(os.path.join(output_dir, f"{output_name}_edges.png"), edges_255)
            
            print(f"  ✓ Saved processed images")
        except Exception as e:
            print(f"  ✗ Error: {e}")
    
    print(f"\nProcessing complete. Results saved to {output_dir}")


def visualize_preprocessing(image_path: str):
    """
    Visualize preprocessing steps for single image.
    
    Args:
        image_path (str): Path to input image
    """
    print(f"Visualizing preprocessing for: {image_path}")
    
    # Load and preprocess
    original, processed, edges = ImagePreprocessor.preprocess_pipeline(image_path)
    
    if original is None:
        print("Failed to preprocess image")
        return
    
    # Create figure
    fig, axes = plt.subplots(2, 2, figsize=(12, 10))
    fig.suptitle(f"Image Preprocessing Pipeline: {os.path.basename(image_path)}", fontsize=14, fontweight='bold')
    
    # Original image
    if len(original.shape) == 3:
        axes[0, 0].imshow(cv2.cvtColor(original, cv2.COLOR_BGR2RGB))
    else:
        axes[0, 0].imshow(original, cmap='gray')
    axes[0, 0].set_title("Original Image")
    axes[0, 0].axis('off')
    
    # Preprocessed image
    axes[0, 1].imshow(processed, cmap='gray')
    axes[0, 1].set_title("Preprocessed (Normalized)")
    axes[0, 1].axis('off')
    
    # Edge detection
    axes[1, 0].imshow(edges, cmap='gray')
    axes[1, 0].set_title("Edge Detection (Canny)")
    axes[1, 0].axis('off')
    
    # Combined
    combined = np.hstack([
        (processed * 255).astype(np.uint8),
        (edges * 255).astype(np.uint8)
    ])
    axes[1, 1].imshow(combined, cmap='gray')
    axes[1, 1].set_title("Processed + Edges")
    axes[1, 1].axis('off')
    
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    import argparse
    
    parser = argparse.ArgumentParser(description="Image preprocessing utility")
    parser.add_argument("--image", help="Visualize single image")
    parser.add_argument("--directory", help="Batch process directory")
    parser.add_argument("--output", default="processed_images", help="Output directory")
    
    args = parser.parse_args()
    
    if args.image:
        visualize_preprocessing(args.image)
    elif args.directory:
        preprocess_directory(args.directory, args.output)
    else:
        print("Usage:")
        print("  Visualize single image:")
        print("    python preprocessing_utils.py --image sample.png")
        print("\n  Batch process directory:")
        print("    python preprocessing_utils.py --directory ./images --output ./output")
