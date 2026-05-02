"""
Tkinter-based GUI for NeuroSketch AI.

Professional interface for uploading images, drawing patterns, and viewing predictions.
"""

import tkinter as tk
from tkinter import filedialog, messagebox, ttk, Canvas
import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageTk
import threading
import io
import os
from typing import Optional, Dict, Tuple
from core.inference import InferenceEngine
from core.preprocess import ImagePreprocessor
from utils.logger import logger
from utils.config import GUI_WINDOW_WIDTH, GUI_WINDOW_HEIGHT, GUI_THEME_COLOR, GUI_ACCENT_COLOR


class ParkinsonDetectionGUI:
    """Main GUI window for Parkinson's disease detection."""
    
    def __init__(self, root: tk.Tk):
        """
        Initialize GUI.
        
        Args:
            root (tk.Tk): Root tkinter window
        """
        self.root = root
        self.root.title("NeuroSketch AI - Parkinson's Detection System")
        self.root.geometry(f"{GUI_WINDOW_WIDTH}x{GUI_WINDOW_HEIGHT + 100}")
        self.root.configure(bg=GUI_THEME_COLOR)
        
        # Initialize inference engine
        self.inference_engine = InferenceEngine()
        
        # State
        self.current_image_path: Optional[str] = None
        self.current_result: Optional[Dict] = None
        self.is_predicting = False
        self.drawing_mode = tk.StringVar(value="spiral")
        self.is_upload_mode = False  # Track if we're predicting uploaded image vs drawing
        
        # Drawing state
        self.draw_image: Optional[Image.Image] = None
        self.draw_context: Optional[ImageDraw.ImageDraw] = None
        self.canvas_width = 300
        self.canvas_height = 300
        
        # Build UI
        self._build_ui()
        
        logger.info("GUI initialized with drawing mode")
    
    def _build_ui(self):
        """Build GUI layout with drawing and prediction features."""
        # Configure style
        style = ttk.Style()
        style.theme_use('clam')
        
        # Main container
        main_container = ttk.Frame(self.root)
        main_container.pack(fill=tk.BOTH, expand=True, padx=10, pady=10)
        
        # Header
        header_frame = ttk.Frame(main_container)
        header_frame.pack(fill=tk.X, pady=(0, 10))
        
        title_label = ttk.Label(
            header_frame,
            text="NeuroSketch AI - Parkinson's Detection",
            font=("Helvetica", 16, "bold")
        )
        title_label.pack(side=tk.LEFT)
        
        # Tabs for different modes
        tab_control = ttk.Notebook(main_container)
        tab_control.pack(fill=tk.BOTH, expand=True)
        
        # Tab 1: Draw Mode
        draw_tab = ttk.Frame(tab_control)
        tab_control.add(draw_tab, text="Draw Pattern")
        self._build_draw_tab(draw_tab)
        
        # Tab 2: Upload Mode
        upload_tab = ttk.Frame(tab_control)
        tab_control.add(upload_tab, text="Upload Image")
        self._build_upload_tab(upload_tab)
    
    def _build_draw_tab(self, parent):
        """Build drawing mode tab."""
        content = ttk.Frame(parent, padding=10)
        content.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Drawing options
        left_panel = ttk.LabelFrame(content, text="Drawing Options", padding=10)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        
        # Pattern selection
        ttk.Label(left_panel, text="Pattern Type:", font=("Helvetica", 10, "bold")).pack(anchor=tk.W, pady=(0, 5))
        
        spiral_radio = ttk.Radiobutton(left_panel, text="Spiral", variable=self.drawing_mode, value="spiral")
        spiral_radio.pack(anchor=tk.W)
        
        wave_radio = ttk.Radiobutton(left_panel, text="Wave", variable=self.drawing_mode, value="wave")
        wave_radio.pack(anchor=tk.W, pady=(0, 15))
        
        # Buttons
        ttk.Label(left_panel, text="Actions:", font=("Helvetica", 10, "bold")).pack(anchor=tk.W, pady=(10, 5))
        
        generate_btn = ttk.Button(left_panel, text="Generate Pattern", command=self._generate_pattern)
        generate_btn.pack(fill=tk.X, pady=5)
        
        clear_draw_btn = ttk.Button(left_panel, text="Clear Drawing", command=self._clear_drawing)
        clear_draw_btn.pack(fill=tk.X, pady=5)
        
        predict_draw_btn = ttk.Button(left_panel, text="Predict Drawing", command=self._predict_drawing)
        predict_draw_btn.pack(fill=tk.X, pady=5)
        
        # Right panel - Canvas
        right_panel = ttk.LabelFrame(content, text="Drawing Canvas", padding=5)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)
        
        self.canvas = Canvas(
            right_panel,
            width=self.canvas_width,
            height=self.canvas_height,
            bg="white",
            cursor="cross"
        )
        self.canvas.pack()
        
        # Initialize drawing image
        self.draw_image = Image.new('RGB', (self.canvas_width, self.canvas_height), 'white')
        self.draw_context = ImageDraw.Draw(self.draw_image)
        self._update_canvas_display()
        
        # Bind mouse events for drawing
        self.canvas.bind("<Button-1>", self._on_canvas_press)
        self.canvas.bind("<B1-Motion>", self._on_canvas_draw)
        self.canvas.bind("<ButtonRelease-1>", self._on_canvas_release)
        
        # Track last position for drawing
        self.last_x = 0
        self.last_y = 0
        self.is_drawing = False
    
    def _build_upload_tab(self, parent):
        """Build upload mode tab."""
        content = ttk.Frame(parent, padding=10)
        content.pack(fill=tk.BOTH, expand=True)
        
        # Left panel - Image preview
        left_panel = ttk.LabelFrame(content, text="Image Preview", padding=10)
        left_panel.pack(side=tk.LEFT, fill=tk.BOTH, expand=True, padx=(0, 10))
        
        self.image_label = ttk.Label(left_panel, text="No image loaded", background="#3C3F4B")
        self.image_label.pack(fill=tk.BOTH, expand=True)
        
        # Button frame
        button_frame = ttk.Frame(left_panel)
        button_frame.pack(fill=tk.X, pady=(10, 0))
        
        upload_btn = ttk.Button(button_frame, text="Upload Image", command=self._upload_image)
        upload_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        process_btn = ttk.Button(button_frame, text="Predict", command=self._predict)
        process_btn.pack(side=tk.LEFT, padx=(0, 5))
        
        clear_btn = ttk.Button(button_frame, text="Clear", command=self._clear)
        clear_btn.pack(side=tk.LEFT)
        
        # Right panel - Results
        right_panel = ttk.LabelFrame(content, text="Prediction Results", padding=10)
        right_panel.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=(10, 0))
        
        # Results text area
        self.result_text = tk.Text(
            right_panel,
            height=20,
            width=40,
            bg="#2E3440",
            fg="#ECEFF4",
            font=("Courier", 9),
            wrap=tk.WORD
        )
        self.result_text.pack(fill=tk.BOTH, expand=True)
        
        # Scrollbar for results
        scrollbar = ttk.Scrollbar(self.result_text)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)
        self.result_text.config(yscrollcommand=scrollbar.set)
        scrollbar.config(command=self.result_text.yview)
        
        # Status bar
        self.status_var = tk.StringVar(value="Ready")
        status_bar = ttk.Label(
            parent,
            textvariable=self.status_var,
            relief=tk.SUNKEN,
            anchor=tk.W
        )
        status_bar.pack(fill=tk.X, pady=(10, 0))
    
    def _generate_pattern(self):
        """Generate spiral or wave pattern on canvas."""
        mode = self.drawing_mode.get()
        
        # Clear canvas
        self.draw_image = Image.new('RGB', (self.canvas_width, self.canvas_height), 'white')
        self.draw_context = ImageDraw.Draw(self.draw_image)
        
        if mode == "spiral":
            self._draw_spiral_pattern()
        elif mode == "wave":
            self._draw_wave_pattern()
        
        self._update_canvas_display()
        logger.info(f"Generated {mode} pattern")
    
    def _draw_spiral_pattern(self):
        """Draw a spiral pattern on the canvas."""
        center_x = self.canvas_width // 2
        center_y = self.canvas_height // 2
        max_radius = min(center_x, center_y) * 0.8
        
        points = []
        num_turns = 3.0
        for angle in np.linspace(0, 2 * np.pi * num_turns, 500):
            radius = (angle / (2 * np.pi * num_turns)) * max_radius
            x = center_x + radius * np.cos(angle)
            y = center_y + radius * np.sin(angle)
            points.append((x, y))
        
        # Draw spiral
        if len(points) > 1:
            self.draw_context.line(points, fill='black', width=2)
    
    def _draw_wave_pattern(self):
        """Draw a wave pattern on the canvas."""
        y_center = self.canvas_height // 2
        points = []
        
        for x in range(0, self.canvas_width, 3):
            y = y_center + 50 * np.sin(2 * np.pi * x / 100)
            y = max(0, min(int(y), self.canvas_height - 1))
            points.append((x, y))
        
        # Draw wave
        if len(points) > 1:
            self.draw_context.line(points, fill='black', width=2)
    
    def _on_canvas_press(self, event):
        """Handle mouse press on canvas."""
        self.is_drawing = True
        self.last_x = event.x
        self.last_y = event.y
    
    def _on_canvas_draw(self, event):
        """Handle mouse drag on canvas to draw."""
        if not self.is_drawing:
            return
        
        # Draw line from last position to current position
        if 0 <= self.last_x < self.canvas_width and 0 <= self.last_y < self.canvas_height:
            if 0 <= event.x < self.canvas_width and 0 <= event.y < self.canvas_height:
                self.draw_context.line(
                    [(self.last_x, self.last_y), (event.x, event.y)],
                    fill='black',
                    width=3
                )
                self._update_canvas_display()
        
        self.last_x = event.x
        self.last_y = event.y
    
    def _on_canvas_release(self, event):
        """Handle mouse release on canvas."""
        self.is_drawing = False

    
    def _clear_drawing(self):
        """Clear the drawing canvas."""
        self.draw_image = Image.new('RGB', (self.canvas_width, self.canvas_height), 'white')
        self.draw_context = ImageDraw.Draw(self.draw_image)
        self._update_canvas_display()
        self.status_var.set("Drawing cleared")
        logger.info("Drawing cleared")
    
    def _update_canvas_display(self):
        """Update canvas display with current drawing."""
        if self.draw_image:
            # Convert PIL image to PhotoImage
            photo_image = ImageTk.PhotoImage(self.draw_image)
            self.canvas.create_image(0, 0, image=photo_image, anchor=tk.NW)
            self.canvas.image = photo_image  # Keep reference
    
    def _predict_drawing(self):
        """Predict on the current drawing."""
        if self.draw_image is None:
            messagebox.showwarning("Warning", "Please generate or modify a drawing first")
            return
        
        # Save drawing to temp file
        temp_path = os.path.join(os.path.dirname(__file__), "..", "temp_draw.png")
        self.draw_image.save(temp_path)
        self.current_image_path = temp_path
        self.is_upload_mode = False  # Set flag for drawing prediction
        
        # Run prediction
        self._predict()
    
    
    
    def _upload_image(self):
        """Upload image file."""
        file_types = [
            ("Image files", "*.png *.jpg *.jpeg *.bmp *.tiff"),
            ("PNG files", "*.png"),
            ("JPG files", "*.jpg *.jpeg"),
            ("All files", "*.*")
        ]
        
        file_path = filedialog.askopenfilename(
            title="Select Image",
            filetypes=file_types
        )
        
        if file_path:
            self.current_image_path = file_path
            self.is_upload_mode = True  # Set flag for uploaded image
            self._display_image(file_path)
            self.status_var.set(f"Image loaded: {file_path.split('/')[-1]}")
            logger.info(f"Image uploaded: {file_path}")
    
    def _display_image(self, image_path: str, max_width: int = 250, max_height: int = 250):
        """
        Display image in GUI.
        
        Args:
            image_path (str): Path to image
            max_width (int): Maximum width
            max_height (int): Maximum height
        """
        try:
            # Load image
            image = cv2.imread(image_path)
            if image is None:
                messagebox.showerror("Error", "Failed to load image")
                return
            
            # Convert to RGB
            image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Resize to fit label
            h, w = image.shape[:2]
            aspect = w / h
            
            if w > max_width or h > max_height:
                if aspect > 1:
                    w = max_width
                    h = int(w / aspect)
                else:
                    h = max_height
                    w = int(h * aspect)
            
            image = cv2.resize(image, (w, h))
            
            # Convert to PIL and display
            image_pil = Image.fromarray(image)
            image_tk = ImageTk.PhotoImage(image_pil)
            
            self.image_label.config(image=image_tk, text="")
            self.image_label.image = image_tk  # Keep reference
        except Exception as e:
            messagebox.showerror("Error", f"Failed to display image: {e}")
            logger.error(f"Error displaying image: {e}")
    
    def _predict(self):
        """Run prediction on uploaded image."""
        if self.current_image_path is None:
            messagebox.showwarning("Warning", "Please upload an image first")
            return
        
        if self.is_predicting:
            messagebox.showinfo("Info", "Prediction already in progress")
            return
        
        # Run in thread to avoid UI freeze
        threading.Thread(target=self._run_prediction, daemon=True).start()
    
    def _run_prediction(self):
        """Execute prediction (runs in separate thread)."""
        self.is_predicting = True
        self.status_var.set("Predicting... Please wait")
        
        try:
            logger.info("Starting prediction...")
            
            # Get prediction using appropriate method
            if self.is_upload_mode:
                # Use ML model only for uploaded images
                result = self.inference_engine.predict_from_image_ml_only(self.current_image_path)
            else:
                # Use ensemble (ML + CNN) for drawings
                result = self.inference_engine.predict_from_image(self.current_image_path)
            
            self.current_result = result
            
            # Display results
            if "error" in result:
                self._display_error(result["error"])
            else:
                self._display_results()
            
            self.status_var.set("Prediction complete")
        except Exception as e:
            self._display_error(f"Prediction failed: {e}")
            logger.error(f"Prediction error: {e}")
        finally:
            self.is_predicting = False
    
    def _display_results(self):
        """
        Display prediction results in text area and popup.
        Shows ML model result for uploads, ensemble result for drawings.
        """
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        
        if self.is_upload_mode:
            # For uploaded images, show ML model result only
            ml_result = self.current_result.get("ml_model", {})
            
            if "error" in ml_result:
                self.result_text.insert(tk.END, f"ERROR: {ml_result['error']}")
                self.result_text.config(state=tk.DISABLED)
                return
            
            prediction = ml_result.get("class", "Unknown")
            confidence = ml_result.get("confidence", 0)
            
            # Display ML result in text area
            report = f"""
╔══════════════════════════════════════════════════════════════════╗
║          PARKINSON'S DETECTION - ML MODEL ANALYSIS              ║
╚══════════════════════════════════════════════════════════════════╝

ML MODEL (Random Forest)
─────────────────────────
  Result:       {prediction}
  Confidence:   {confidence:.1%}

EXTRACTED FEATURES
──────────────────
  Tremor Frequency:    {self.current_result.get('features', {}).get('tremor_frequency', 0):.3f}
  Line Smoothness:     {self.current_result.get('features', {}).get('line_smoothness', 0):.3f}
  Curvature Variance:  {self.current_result.get('features', {}).get('curvature_variance', 0):.3f}
  Drawing Pressure:    {self.current_result.get('features', {}).get('drawing_pressure', 0):.3f}
  Stroke Continuity:   {self.current_result.get('features', {}).get('stroke_continuity', 0):.3f}
  Fractal Dimension:   {self.current_result.get('features', {}).get('fractal_dimension', 0):.3f}

TIMESTAMP: {self.current_result.get('timestamp', 'N/A')}
──────────────────────────────────────────────────────────────────
"""
            
            self.result_text.insert(tk.END, report)
            
            # Show popup with ML result
            title = f"✅ ML MODEL RESULT: {prediction}\nConfidence: {confidence:.1%}"
            messagebox.showinfo("Prediction Complete", title)
        else:
            # For drawings, show ensemble result
            ensemble = self.current_result.get("ensemble", {})
            prediction = ensemble.get("class", "Unknown")
            confidence = ensemble.get("confidence", 0)
            
            # Generate full report
            report = self.inference_engine.get_prediction_report(self.current_result)
            self.result_text.insert(tk.END, report)
            
            # Show popup with ensemble result
            title = f"✅ PREDICTION: {prediction} ({confidence:.1%})"
            messagebox.showinfo("Prediction Complete", title)
        
        self.result_text.config(state=tk.DISABLED)
    
    def _display_error(self, error_message: str):
        """
        Display error message.
        
        Args:
            error_message (str): Error text
        """
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        self.result_text.insert(tk.END, f"ERROR:\n{error_message}")
        self.result_text.config(state=tk.DISABLED)
        
        messagebox.showerror("Error", error_message)
    
    def _clear(self):
        """Clear current image and results."""
        self.current_image_path = None
        self.current_result = None
        self.image_label.config(image="", text="No image loaded")
        self.result_text.config(state=tk.NORMAL)
        self.result_text.delete(1.0, tk.END)
        self.result_text.config(state=tk.DISABLED)
        self.status_var.set("Ready")
        logger.info("GUI cleared")


def main():
    """Run GUI application."""
    root = tk.Tk()
    app = ParkinsonDetectionGUI(root)
    root.mainloop()


if __name__ == "__main__":
    main()
