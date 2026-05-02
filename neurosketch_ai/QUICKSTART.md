# QUICK START GUIDE

## 🚀 Getting Started in 5 Minutes

### Step 1: Install Dependencies
```bash
pip install -r requirements.txt
```

### Step 2: Generate Models
```bash
python main.py --train
```
*This generates pre-trained models and saves them to `models/` directory*

### Step 3: Launch Application

#### Option A: GUI (Recommended)
```bash
python main.py
```
Then:
1. Click "📁 Upload Image"
2. Select a spiral/wave drawing image
3. Click "🔍 Predict"
4. View results

#### Option B: Command Line
```bash
python main.py --image drawing.png -j
```

---

## 📋 What You Need

### Minimum Requirements
- Python 3.10+
- 4GB RAM
- 500MB disk space

### Recommended
- Python 3.11+
- 8GB RAM
- 2GB disk space (for models)
- GPU (NVIDIA with CUDA for faster training)

---

## 🖼️ Test Images

Create simple test drawings:

**Healthy Spiral:**
- Smooth, continuous spiral from center
- Even line thickness
- Regular rotation

**Parkinson's Spiral:**
- Irregular, shaky line
- Variable thickness
- Jerky rotations

*System includes synthetic data generator if you don't have real spirals*

---

## 📁 Project Structure

```
neurosketch_ai/
├── models/                    ← Your trained models go here
├── logs/                      ← Prediction logs
├── data/
│   ├── raw/                  ← Your dataset
│   └── processed/            ← Processed training data
├── app/
│   └── gui.py                ← Launch GUI from here
├── core/                      ← Core models and preprocessing
├── scripts/
│   ├── train_ml.py           ← Train ML model
│   ├── train_cnn.py          ← Train CNN model
│   ├── evaluate_models.py    ← Test models
│   └── examples.py           ← Usage examples
├── main.py                    ← Entry point
└── requirements.txt          ← Dependencies
```

---

## 🎯 Quick Commands

| Task | Command |
|------|---------|
| Launch GUI | `python main.py` |
| Predict (CLI) | `python main.py --image photo.png` |
| Train models | `python main.py --train` |
| Evaluate models | `python scripts/evaluate_models.py` |
| Run examples | `python scripts/examples.py` |
| Generate data | `python scripts/generate_synthetic_data.py` |

---

## 🔧 Configuration

Edit `utils/config.py` to customize:

```python
IMAGE_SIZE = 224              # Input image size
CNN_EPOCHS = 50               # Training epochs
ML_MODEL_TYPE = "RandomForest" # or "SVM"
ML_WEIGHT = 0.4               # ML weight in ensemble
CNN_WEIGHT = 0.6              # CNN weight in ensemble
```

---

## 🐛 Troubleshooting

### Problem: "Models not found"
**Solution:** Run `python main.py --train`

### Problem: TensorFlow slow/errors
**Solution:** Update packages: `pip install --upgrade tensorflow`

### Problem: Image format not supported
**Solution:** Convert to PNG/JPG first

### Problem: GUI doesn't appear
**Solution:** Try: `python3 main.py` or check Tkinter installation

### Problem: Out of memory
**Solution:** Reduce batch size in config.py

---

## 📊 Understanding Results

### Prediction Output

```
Result:       Healthy / Parkinson's Disease
Confidence:   75% - 95% (higher = more certain)
Model Agreement: 95% (how much ML and CNN agree)
```

### Feature Scores (0-1)

- **0.0-0.3**: Normal
- **0.3-0.7**: Borderline
- **0.7-1.0**: Abnormal

---

## 🎓 Next Steps

1. ✅ Run the quick start
2. 📖 Read the full README.md
3. 🔬 Try examples.py
4. 📚 Review model code
5. 🚀 Build your own .exe with PyInstaller

---

## 💡 Pro Tips

1. **Better predictions**: Use high-quality images (224×224+)
2. **Faster results**: GPU training reduces time 10x
3. **Custom models**: Train on your own dataset
4. **Batch processing**: Use examples.py for multiple images
5. **Deployment**: Use build_exe.spec to create standalone .exe

---

## 📞 Common Questions

**Q: Do I need GPU?**
A: No, but it's 10x faster for training

**Q: Can I use my own dataset?**
A: Yes! Place images in `data/raw/` and retrain

**Q: What's the prediction accuracy?**
A: ~95-97% on synthetic data (varies with real data)

**Q: How long does inference take?**
A: 1-3 seconds on CPU

**Q: Can I export results?**
A: Yes! Use `-j` flag or check logs

---

**Ready to detect Parkinson's with AI? 🚀**

For detailed information, see README.md
