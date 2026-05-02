# NeuroSketch AI - Drawing Features

## New Capabilities

The NeuroSketch AI application now includes advanced drawing features for testing Parkinson's disease detection directly from the GUI.

### Drawing Tab Features

#### 1. **Pattern Selection**
- **Spiral Mode**: Generate smooth spiral drawings
- **Wave Mode**: Generate wave pattern drawings

#### 2. **Drawing Actions**

##### Generate Pattern
- Automatically draws a perfect spiral or wave pattern
- Useful for creating baseline test patterns
- Can be used to demonstrate healthy vs. Parkinson's drawings

##### Clear Drawing
- Clears the current drawing from the canvas
- Resets to blank white canvas
- Ready for new patterns

##### Predict Drawing
- Makes a prediction on the current drawing
- Analyzes the pattern using both ML and CNN models
- Shows confidence scores and risk assessment

### Drawing Canvas
- **Interactive 300x300 pixel canvas**
- **Real-time display** of drawn patterns
- **White background** for clear visibility
- **Black drawing color** for high contrast

### Two-Tab Interface

#### Tab 1: Draw Pattern
- Generate, modify, and test custom drawings
- Real-time canvas visualization
- Direct prediction on drawn patterns

#### Tab 2: Upload Image
- Traditional file upload mode
- Preview uploaded images
- Predict on uploaded files
- Full results reporting

## Risk Categories

The application now recognizes three risk levels:

1. **Healthy** (0-5% tremor): Smooth, controlled drawings
2. **High-Risk** (10% tremor): Subtle signs of tremor
3. **Parkinson's** (20-50% tremor): Significant tremor symptoms

## How to Use

1. **Launch the Application**
   ```bash
   python main.py --gui
   ```

2. **Generate a Pattern**
   - Click the "Draw Pattern" tab
   - Select "Spiral" or "Wave"
   - Click "Generate Pattern"

3. **Make a Prediction**
   - After generating a pattern, click "Predict Drawing"
   - View results in the results panel

4. **Or Upload an Image**
   - Click the "Upload Image" tab
   - Click "Upload Image" to select a file
   - Click "Predict" to analyze

## Generated Test Images

Test image dataset (30 total):
- `healthy_spiral_*.png` - 5 images
- `healthy_wave_*.png` - 5 images
- `highrisk_spiral_*.png` - 5 images
- `highrisk_wave_*.png` - 5 images
- `parkinsons_spiral_*.png` - 5 images
- `parkinsons_wave_*.png` - 5 images

Located in: `data/test_images/raw/`

## Technical Details

### Pattern Generation Algorithm

**Spiral:**
- Mathematical spiral equation: r = a + b*θ
- 3.0 rotations around center
- Smooth curve drawing

**Wave:**
- Sinusoidal wave pattern
- Horizontal oscillation
- Constant frequency variation

### Noise Simulation

- **Healthy**: 0-5% Gaussian noise (minimal tremor)
- **High-Risk**: 8-15% Gaussian noise (subtle tremor)
- **Parkinson's**: 20-50% Gaussian noise (significant tremor)

This noise simulates hand tremor, the key symptom of Parkinson's disease.
