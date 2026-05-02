"""
Script to generate test images for model evaluation and inference testing.

Generates synthetic spiral and wave drawings representing both healthy and Parkinson's cases.
"""

import os
import sys
import cv2
import numpy as np
from pathlib import Path
from typing import Tuple

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.logger import logger
from utils.config import SYNTHETIC_IMAGE_SIZE


class TestImageGenerator:
    """Generate test images for model evaluation."""
    
    TEST_IMAGES_DIR = os.path.join(os.path.dirname(__file__), '..', 'data', 'test_images')
    RAW_DIR = os.path.join(TEST_IMAGES_DIR, 'raw')
    PROCESSED_DIR = os.path.join(TEST_IMAGES_DIR, 'processed')
    
    @staticmethod
    def draw_spiral(image_size: Tuple[int, int] = SYNTHETIC_IMAGE_SIZE,
                    num_turns: float = 3.0,
                    noise_level: float = 0.0) -> np.ndarray:
        """
        Draw a spiral on a blank image.
        
        Args:
            image_size (Tuple): Image dimensions
            num_turns (float): Number of spiral rotations
            noise_level (float): Gaussian noise amplitude (0-1)
            
        Returns:
            np.ndarray: Image with spiral
        """
        image = np.ones(image_size, dtype=np.uint8) * 255
        
        center_x, center_y = image_size[0] // 2, image_size[1] // 2
        max_radius = min(center_x, center_y) * 0.8
        
        points = []
        for angle in np.linspace(0, 2 * np.pi * num_turns, 1000):
            radius = (angle / (2 * np.pi * num_turns)) * max_radius
            x = center_x + radius * np.cos(angle)
            y = center_y + radius * np.sin(angle)
            points.append([x, y])
        
        points = np.array(points, dtype=np.int32)
        cv2.polylines(image, [points], False, 0, 2)
        
        if noise_level > 0:
            noise = np.random.normal(0, noise_level * 25, image.shape).astype(np.float32)
            image = cv2.addWeighted(image.astype(np.float32), 1.0, noise, 1.0, 0)
            image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    @staticmethod
    def draw_wave(image_size: Tuple[int, int] = SYNTHETIC_IMAGE_SIZE,
                  amplitude: float = 1.0,
                  frequency: float = 1.0,
                  noise_level: float = 0.0) -> np.ndarray:
        """
        Draw a wave pattern on a blank image.
        
        Args:
            image_size (Tuple): Image dimensions
            amplitude (float): Wave amplitude
            frequency (float): Wave frequency
            noise_level (float): Gaussian noise amplitude
            
        Returns:
            np.ndarray: Image with wave
        """
        image = np.ones(image_size, dtype=np.uint8) * 255
        
        x_start, x_end = 0, image_size[0]
        y_center = image_size[1] // 2
        
        points = []
        for x in range(x_start, x_end, 5):
            y = y_center + amplitude * 30 * np.sin(2 * np.pi * frequency * x / 100)
            y = max(0, min(int(y), image_size[1] - 1))
            points.append([x, y])
        
        points = np.array(points, dtype=np.int32)
        cv2.polylines(image, [points], False, 0, 2)
        
        if noise_level > 0:
            noise = np.random.normal(0, noise_level * 25, image.shape).astype(np.float32)
            image = cv2.addWeighted(image.astype(np.float32), 1.0, noise, 1.0, 0)
            image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    @classmethod
    def generate_test_images(cls, num_samples_per_class: int = 5) -> dict:
        """
        Generate test images for healthy and Parkinson's cases.
        
        Args:
            num_samples_per_class (int): Number of samples per class
            
        Returns:
            dict: Summary of generated images
        """
        # Create directories
        os.makedirs(cls.RAW_DIR, exist_ok=True)
        os.makedirs(cls.PROCESSED_DIR, exist_ok=True)
        
        summary = {
            'healthy_spiral': 0,
            'healthy_wave': 0,
            'highrisk_spiral': 0,
            'highrisk_wave': 0,
            'parkinsons_spiral': 0,
            'parkinsons_wave': 0
        }
        
        logger.info(f"Generating {num_samples_per_class} test samples per class...")
        
        # Generate healthy spiral drawings (low noise)
        for i in range(num_samples_per_class):
            image = cls.draw_spiral(noise_level=np.random.uniform(0, 0.05))
            image_resized = cv2.resize(image, (224, 224))
            filename = f"healthy_spiral_{i+1:03d}.png"
            cv2.imwrite(os.path.join(cls.RAW_DIR, filename), image_resized)
            summary['healthy_spiral'] += 1
        
        # Generate healthy wave drawings (low noise)
        for i in range(num_samples_per_class):
            image = cls.draw_wave(noise_level=np.random.uniform(0, 0.05))
            image_resized = cv2.resize(image, (224, 224))
            filename = f"healthy_wave_{i+1:03d}.png"
            cv2.imwrite(os.path.join(cls.RAW_DIR, filename), image_resized)
            summary['healthy_wave'] += 1
        
        # Generate high-risk spiral drawings (intermediate noise, 10% tremor risk)
        for i in range(num_samples_per_class):
            image = cls.draw_spiral(noise_level=np.random.uniform(0.08, 0.15))
            image_resized = cv2.resize(image, (224, 224))
            filename = f"highrisk_spiral_{i+1:03d}.png"
            cv2.imwrite(os.path.join(cls.RAW_DIR, filename), image_resized)
            summary['highrisk_spiral'] += 1
        
        # Generate high-risk wave drawings (intermediate noise, 10% tremor risk)
        for i in range(num_samples_per_class):
            image = cls.draw_wave(noise_level=np.random.uniform(0.08, 0.15))
            image_resized = cv2.resize(image, (224, 224))
            filename = f"highrisk_wave_{i+1:03d}.png"
            cv2.imwrite(os.path.join(cls.RAW_DIR, filename), image_resized)
            summary['highrisk_wave'] += 1
        
        # Generate Parkinson's spiral drawings (high noise, tremor)
        for i in range(num_samples_per_class):
            image = cls.draw_spiral(noise_level=np.random.uniform(0.2, 0.5))
            image_resized = cv2.resize(image, (224, 224))
            filename = f"parkinsons_spiral_{i+1:03d}.png"
            cv2.imwrite(os.path.join(cls.RAW_DIR, filename), image_resized)
            summary['parkinsons_spiral'] += 1
        
        # Generate Parkinson's wave drawings (high noise, tremor)
        for i in range(num_samples_per_class):
            image = cls.draw_wave(noise_level=np.random.uniform(0.2, 0.5))
            image_resized = cv2.resize(image, (224, 224))
            filename = f"parkinsons_wave_{i+1:03d}.png"
            cv2.imwrite(os.path.join(cls.RAW_DIR, filename), image_resized)
            summary['parkinsons_wave'] += 1
        
        total_generated = sum(summary.values())
        logger.info(f"Generated {total_generated} test images in {cls.RAW_DIR}")
        logger.info(f"  - Healthy spirals: {summary['healthy_spiral']}")
        logger.info(f"  - Healthy waves: {summary['healthy_wave']}")
        logger.info(f"  - High-Risk spirals (10% tremor): {summary['highrisk_spiral']}")
        logger.info(f"  - High-Risk waves (10% tremor): {summary['highrisk_wave']}")
        logger.info(f"  - Parkinson's spirals: {summary['parkinsons_spiral']}")
        logger.info(f"  - Parkinson's waves: {summary['parkinsons_wave']}")
        
        return summary


if __name__ == "__main__":
    try:
        generator = TestImageGenerator()
        summary = generator.generate_test_images(num_samples_per_class=5)
        logger.info("Test image generation completed successfully!")
    except Exception as e:
        logger.error(f"Error generating test images: {str(e)}")
        sys.exit(1)
