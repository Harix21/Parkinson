"""
Image preprocessing pipeline for NeuroSketch AI.

This module handles all image preprocessing tasks including resizing, grayscale conversion,
blurring, thresholding, and edge detection.
"""

import cv2
import numpy as np
from typing import Tuple, Optional
from utils.config import (
    IMAGE_SIZE, GRAYSCALE, GAUSSIAN_BLUR_KERNEL, GAUSSIAN_BLUR_SIGMA,
    CANNY_THRESHOLD_LOW, CANNY_THRESHOLD_HIGH, ADAPTIVE_THRESHOLD_BLOCK_SIZE,
    ADAPTIVE_THRESHOLD_CONSTANT
)


class ImagePreprocessor:
    """Handles image preprocessing operations."""
    
    @staticmethod
    def load_image(image_path: str) -> Optional[np.ndarray]:
        """
        Load an image from disk.
        
        Args:
            image_path (str): Path to the image file
            
        Returns:
            Optional[np.ndarray]: Loaded image or None if loading fails
        """
        try:
            image = cv2.imread(image_path)
            if image is None:
                raise ValueError(f"Failed to load image: {image_path}")
            
            # Ensure image is in proper format (should be BGR from OpenCV)
            # Convert RGB to BGR if necessary (for images from PIL)
            if len(image.shape) == 3 and image.shape[2] == 3:
                # Check if it looks like RGB (created by PIL, not OpenCV)
                # We'll keep as-is since OpenCV should handle it
                pass
            
            return image
        except Exception as e:
            print(f"Error loading image: {e}")
            return None
    
    @staticmethod
    def resize_image(image: np.ndarray, size: int = IMAGE_SIZE) -> np.ndarray:
        """
        Resize image to specified square dimensions.
        
        Args:
            image (np.ndarray): Input image
            size (int): Target size (creates size x size image)
            
        Returns:
            np.ndarray: Resized image
        """
        return cv2.resize(image, (size, size), interpolation=cv2.INTER_LINEAR)
    
    @staticmethod
    def to_grayscale(image: np.ndarray) -> np.ndarray:
        """
        Convert image to grayscale.
        
        Args:
            image (np.ndarray): Input image
            
        Returns:
            np.ndarray: Grayscale image
        """
        if len(image.shape) == 3:
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        return image
    
    @staticmethod
    def apply_gaussian_blur(image: np.ndarray, 
                          kernel_size: Tuple[int, int] = GAUSSIAN_BLUR_KERNEL,
                          sigma: float = GAUSSIAN_BLUR_SIGMA) -> np.ndarray:
        """
        Apply Gaussian blur to reduce noise.
        
        Args:
            image (np.ndarray): Input image
            kernel_size (Tuple[int, int]): Kernel size
            sigma (float): Standard deviation
            
        Returns:
            np.ndarray: Blurred image
        """
        return cv2.GaussianBlur(image, kernel_size, sigma)
    
    @staticmethod
    def apply_adaptive_threshold(image: np.ndarray,
                                block_size: int = ADAPTIVE_THRESHOLD_BLOCK_SIZE,
                                constant: float = ADAPTIVE_THRESHOLD_CONSTANT) -> np.ndarray:
        """
        Apply adaptive thresholding for better edge preservation.
        
        Args:
            image (np.ndarray): Input grayscale image
            block_size (int): Block size for thresholding
            constant (float): Constant subtracted from mean
            
        Returns:
            np.ndarray: Thresholded image
        """
        if block_size % 2 == 0:
            block_size += 1
        return cv2.adaptiveThreshold(image, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                     cv2.THRESH_BINARY, block_size, constant)
    
    @staticmethod
    def detect_edges(image: np.ndarray,
                    low_threshold: int = CANNY_THRESHOLD_LOW,
                    high_threshold: int = CANNY_THRESHOLD_HIGH) -> np.ndarray:
        """
        Detect edges using Canny edge detector.
        
        Args:
            image (np.ndarray): Input grayscale image
            low_threshold (int): Low threshold for edge detection
            high_threshold (int): High threshold for edge detection
            
        Returns:
            np.ndarray: Edge-detected image
        """
        return cv2.Canny(image, low_threshold, high_threshold)
    
    @staticmethod
    def skeletonize(image: np.ndarray) -> np.ndarray:
        """
        Skeletonize a binary image (extract skeleton).
        
        Args:
            image (np.ndarray): Input binary image
            
        Returns:
            np.ndarray: Skeletonized image
        """
        # Create kernel
        kernel = cv2.getStructuringElement(cv2.MORPH_CROSS, (3, 3))
        skeleton = np.zeros_like(image)
        
        # Apply morphological operations
        eroded = cv2.erode(image, kernel)
        temp = cv2.dilate(eroded, kernel)
        temp = cv2.subtract(image, temp)
        skeleton = cv2.bitwise_or(skeleton, temp)
        
        return skeleton
    
    @staticmethod
    def normalize_image(image: np.ndarray) -> np.ndarray:
        """
        Normalize image to [0, 1] range.
        
        Args:
            image (np.ndarray): Input image
            
        Returns:
            np.ndarray: Normalized image
        """
        return image.astype(np.float32) / 255.0
    
    @classmethod
    def preprocess_pipeline(cls, image_path: str, apply_skeletonization: bool = False) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Complete preprocessing pipeline.
        
        Args:
            image_path (str): Path to input image
            apply_skeletonization (bool): Whether to apply skeletonization
            
        Returns:
            Tuple[np.ndarray, np.ndarray, np.ndarray]: (original, processed, edges) images
        """
        # Load image
        image = cls.load_image(image_path)
        if image is None:
            return None, None, None
        
        original = image.copy()
        
        # Preprocessing steps
        image = cls.resize_image(image)
        
        if GRAYSCALE:
            image = cls.to_grayscale(image)
        
        image = cls.apply_gaussian_blur(image)
        image = cls.apply_adaptive_threshold(image)
        
        # Edge detection
        edges = cls.detect_edges(image)
        
        # Optional skeletonization
        if apply_skeletonization:
            image = cls.skeletonize(image)
        
        # Normalize for model input
        processed = cls.normalize_image(image)
        edges_normalized = cls.normalize_image(edges)
        
        return original, processed, edges_normalized
