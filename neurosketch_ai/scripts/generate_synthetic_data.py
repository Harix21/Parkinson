"""
Script to generate synthetic Parkinson's dataset.

Generates spiral drawings with varying levels of noise to simulate Parkinson's symptoms.
"""

import os
import cv2
import numpy as np
from typing import Tuple
from utils.logger import logger
from utils.config import (
    SYNTHETIC_SAMPLES_PER_CLASS, SYNTHETIC_IMAGE_SIZE,
    SPIRAL_NOISE_LEVEL, PROCESSED_DATA_DIR
)


class SyntheticDataGenerator:
    """Generate synthetic spiral drawings for training."""
    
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
            # Spiral equation: r = a + b*theta
            radius = (angle / (2 * np.pi * num_turns)) * max_radius
            
            x = center_x + radius * np.cos(angle)
            y = center_y + radius * np.sin(angle)
            
            points.append([x, y])
        
        points = np.array(points, dtype=np.int32)
        
        # Draw spiral
        cv2.polylines(image, [points], False, 0, 2)
        
        # Add noise (tremor simulation)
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
        
        # Draw wave
        cv2.polylines(image, [points], False, 0, 2)
        
        # Add noise
        if noise_level > 0:
            noise = np.random.normal(0, noise_level * 25, image.shape).astype(np.float32)
            image = cv2.addWeighted(image.astype(np.float32), 1.0, noise, 1.0, 0)
            image = np.clip(image, 0, 255).astype(np.uint8)
        
        return image
    
    @classmethod
    def generate_dataset(cls, num_samples: int = SYNTHETIC_SAMPLES_PER_CLASS) -> Tuple[np.ndarray, np.ndarray]:
        """
        Generate synthetic dataset.
        
        Args:
            num_samples (int): Samples per class
            
        Returns:
            Tuple[np.ndarray, np.ndarray]: (images, labels)
        """
        logger.info(f"Generating synthetic dataset: {num_samples} samples per class")
        
        X = []
        y = []
        
        # Healthy drawings (low noise)
        for i in range(num_samples // 2):
            image = cls.draw_spiral(noise_level=np.random.uniform(0, 0.05))
            X.append(cv2.resize(image, (224, 224)))
            y.append(0)
            
            image = cls.draw_wave(noise_level=np.random.uniform(0, 0.05))
            X.append(cv2.resize(image, (224, 224)))
            y.append(0)
        
        # Parkinson's drawings (high noise, indicating tremor)
        for i in range(num_samples // 2):
            image = cls.draw_spiral(noise_level=np.random.uniform(0.2, 0.5))
            X.append(cv2.resize(image, (224, 224)))
            y.append(1)
            
            image = cls.draw_wave(noise_level=np.random.uniform(0.2, 0.5))
            X.append(cv2.resize(image, (224, 224)))
            y.append(1)
        
        X = np.array(X, dtype=np.float32) / 255.0
        y = np.array(y, dtype=np.int32)
        
        logger.info(f"Generated {len(X)} images - Healthy: {np.sum(y==0)}, Parkinson's: {np.sum(y==1)}")
        
        return X, y
    
    @classmethod
    def save_dataset(cls, X: np.ndarray, y: np.ndarray, split: str = "train"):
        """
        Save dataset to disk.
        
        Args:
            X (np.ndarray): Images
            y (np.ndarray): Labels
            split (str): Dataset split name
        """
        os.makedirs(PROCESSED_DATA_DIR, exist_ok=True)
        
        np.save(os.path.join(PROCESSED_DATA_DIR, f"X_{split}.npy"), X)
        np.save(os.path.join(PROCESSED_DATA_DIR, f"y_{split}.npy"), y)
        
        logger.info(f"Dataset saved to {PROCESSED_DATA_DIR}")


if __name__ == "__main__":
    generator = SyntheticDataGenerator()
    
    # Generate and save dataset
    X_train, y_train = generator.generate_dataset()
    generator.save_dataset(X_train, y_train, split="train")
    
    X_test, y_test = generator.generate_dataset(num_samples=100)
    generator.save_dataset(X_test, y_test, split="test")
    
    logger.info("Synthetic dataset generation complete")
