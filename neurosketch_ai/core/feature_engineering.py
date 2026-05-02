"""
Feature engineering module for NeuroSketch AI.

Extracts advanced features from preprocessed images for classical ML models.
Features include tremor frequency, curvature, stroke properties, and fractal dimension.
"""

import numpy as np
import cv2
from scipy import ndimage
from scipy.fft import fft
from typing import Dict, List
from utils.config import FRACTAL_DIMENSION_ITERATIONS


class FeatureExtractor:
    """Extracts features from preprocessed images for ML models."""
    
    @staticmethod
    def extract_tremor_frequency(image: np.ndarray) -> float:
        """
        Extract tremor frequency using FFT on image contours.
        
        Tremor appears as oscillations in the drawing. FFT captures frequency components.
        
        Args:
            image (np.ndarray): Binary preprocessed image
            
        Returns:
            float: Dominant frequency component (normalized to 0-1)
        """
        # Find contours
        contours, _ = cv2.findContours(image.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return 0.0
        
        # Get largest contour
        contour = max(contours, key=cv2.contourArea)
        
        if len(contour) < 10:
            return 0.0
        
        # Extract x and y coordinates
        x_coords = contour[:, 0, 0]
        y_coords = contour[:, 0, 1]
        
        # Apply FFT
        fft_x = np.abs(fft(x_coords))
        fft_y = np.abs(fft(y_coords))
        
        # Get dominant frequency (excluding DC component)
        dominant_freq = (np.max(fft_x[1:]) + np.max(fft_y[1:])) / (2 * len(x_coords))
        
        return min(dominant_freq, 1.0)
    
    @staticmethod
    def extract_line_smoothness(image: np.ndarray) -> float:
        """
        Calculate line smoothness using gradient analysis.
        
        Smoother lines have lower gradient variations. Parkinsonian tremor creates irregular lines.
        
        Args:
            image (np.ndarray): Binary preprocessed image
            
        Returns:
            float: Smoothness score (0-1, higher = smoother)
        """
        # Calculate gradients
        gx = cv2.Sobel(image, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(image, cv2.CV_32F, 0, 1, ksize=3)
        
        # Calculate magnitude
        magnitude = np.sqrt(gx**2 + gy**2)
        
        # Smoothness = inverse of gradient variance (normalized)
        gradient_var = np.var(magnitude)
        smoothness = 1.0 / (1.0 + gradient_var / 100.0)
        
        return smoothness
    
    @staticmethod
    def extract_curvature_variance(image: np.ndarray) -> float:
        """
        Calculate variance in curvature along the drawn line.
        
        Parkinson's patients show abnormal curvature patterns.
        
        Args:
            image (np.ndarray): Binary preprocessed image
            
        Returns:
            float: Curvature variance (normalized)
        """
        contours, _ = cv2.findContours(image.astype(np.uint8), cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        
        if len(contours) == 0:
            return 0.0
        
        contour = max(contours, key=cv2.contourArea)
        
        if len(contour) < 5:
            return 0.0
        
        # Approximate contour to smooth it
        contour_approx = cv2.approxPolyDP(contour, 2, False)
        
        if len(contour_approx) < 3:
            return 0.0
        
        # Calculate curvature at each point
        curvatures = []
        for i in range(1, len(contour_approx) - 1):
            p1 = contour_approx[i - 1][0]
            p2 = contour_approx[i][0]
            p3 = contour_approx[i + 1][0]
            
            # Vector cross product for curvature
            v1 = p2 - p1
            v2 = p3 - p2
            cross = v1[0] * v2[1] - v1[1] * v2[0]
            curvatures.append(abs(cross))
        
        if len(curvatures) == 0:
            return 0.0
        
        # Variance normalized to 0-1
        curvature_var = np.var(curvatures)
        normalized_var = min(curvature_var / 1000.0, 1.0)
        
        return normalized_var
    
    @staticmethod
    def extract_drawing_pressure_proxy(image: np.ndarray) -> float:
        """
        Extract proxy for drawing pressure using pixel intensity distribution.
        
        Darker/more intense areas suggest heavier drawing pressure.
        
        Args:
            image (np.ndarray): Grayscale preprocessed image (0-255)
            
        Returns:
            float: Pressure proxy (0-1)
        """
        # Get non-zero pixels (drawn areas)
        non_zero = image[image > 0]
        
        if len(non_zero) == 0:
            return 0.0
        
        # Mean intensity as proxy for pressure
        mean_intensity = np.mean(non_zero)
        normalized_pressure = mean_intensity / 255.0
        
        return normalized_pressure
    
    @staticmethod
    def extract_stroke_continuity(image: np.ndarray) -> float:
        """
        Measure stroke continuity/connectivity.
        
        Broken or disconnected strokes indicate motor control issues.
        
        Args:
            image (np.ndarray): Binary preprocessed image
            
        Returns:
            float: Continuity score (0-1, higher = more continuous)
        """
        # Label connected components
        labeled, num_components = ndimage.label(image)
        
        # Get sizes of components
        if num_components == 0:
            return 0.0
        
        sizes = ndimage.sum(image, labeled, range(num_components + 1))
        
        # Largest component size / total pixels
        largest_component_size = np.max(sizes)
        total_drawn_pixels = np.sum(image)
        
        if total_drawn_pixels == 0:
            return 0.0
        
        continuity = largest_component_size / total_drawn_pixels
        
        return continuity
    
    @staticmethod
    def extract_fractal_dimension(image: np.ndarray, iterations: int = FRACTAL_DIMENSION_ITERATIONS) -> float:
        """
        Calculate fractal dimension using box-counting method.
        
        Complex/irregular drawings (Parkinson's) have different fractal dimensions.
        
        Args:
            image (np.ndarray): Binary preprocessed image
            size (int): Number of iterations
            
        Returns:
            float: Fractal dimension (typically 1-2)
        """
        # Box counting method
        counts = []
        sizes = []
        
        for i in range(1, iterations):
            box_size = 2 ** i
            if box_size > min(image.shape):
                break
            
            # Count boxes containing foreground
            count = 0
            for x in range(0, image.shape[0], box_size):
                for y in range(0, image.shape[1], box_size):
                    box = image[x:x+box_size, y:y+box_size]
                    if np.any(box):
                        count += 1
            
            counts.append(count)
            sizes.append(1.0 / box_size)
        
        if len(counts) < 2:
            return 1.5
        
        # Fit line in log-log space
        log_sizes = np.log(sizes)
        log_counts = np.log(counts)
        
        # Linear regression to find fractal dimension
        coeffs = np.polyfit(log_sizes, log_counts, 1)
        fractal_dim = abs(coeffs[0])
        
        # Normalize to 0-1
        normalized_dim = min(fractal_dim / 2.0, 1.0)
        
        return normalized_dim
    
    @staticmethod
    def extract_image_statistics(image: np.ndarray) -> Dict[str, float]:
        """
        Extract basic image statistics.
        
        Args:
            image (np.ndarray): Preprocessed image
            
        Returns:
            Dict[str, float]: Dictionary of statistics
        """
        return {
            "mean_intensity": float(np.mean(image)),
            "std_intensity": float(np.std(image)),
            "max_intensity": float(np.max(image)),
            "pixel_density": float(np.sum(image > 0) / image.size),
        }
    
    @classmethod
    def extract_all_features(cls, image: np.ndarray) -> Dict[str, float]:
        """
        Extract all features from preprocessed image.
        
        Args:
            image (np.ndarray): Binary preprocessed image (0-1)
            
        Returns:
            Dict[str, float]: Dictionary of all extracted features
        """
        # Convert to 0-255 range for some methods
        image_255 = (image * 255).astype(np.uint8)
        
        features = {
            "tremor_frequency": cls.extract_tremor_frequency(image_255),
            "line_smoothness": cls.extract_line_smoothness(image_255),
            "curvature_variance": cls.extract_curvature_variance(image_255),
            "drawing_pressure": cls.extract_drawing_pressure_proxy(image_255),
            "stroke_continuity": cls.extract_stroke_continuity(image_255),
            "fractal_dimension": cls.extract_fractal_dimension(image_255),
        }
        
        # Add image statistics
        stats = cls.extract_image_statistics(image)
        features.update(stats)
        
        return features
    
    @staticmethod
    def features_to_array(features: Dict[str, float]) -> np.ndarray:
        """
        Convert features dictionary to numpy array for model input.
        
        Args:
            features (Dict[str, float]): Dictionary of features
            
        Returns:
            np.ndarray: Feature array
        """
        feature_order = [
            "tremor_frequency",
            "line_smoothness",
            "curvature_variance",
            "drawing_pressure",
            "stroke_continuity",
            "fractal_dimension",
            "mean_intensity",
            "std_intensity",
            "max_intensity",
            "pixel_density"
        ]
        
        return np.array([features.get(f, 0.0) for f in feature_order])
