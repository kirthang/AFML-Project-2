# 🚀 Complete Setup Instructions

## Step-by-Step Guide to Run the Project

---

## ✅ Prerequisites

Before starting, ensure you have:

1. **Python 3.8 or higher**
   ```bash
   python --version  # Should show 3.8+
   ```

2. **pip (Python package manager)**
   ```bash
   pip --version
   ```

3. **Git** (for version control)
   ```bash
   git --version
   ```

4. **At least 2GB free disk space**

5. **Your datasets**:
   - `crop_yield.csv` (India data)
   - `enhanced_canadian_farm_production_dataset.csv` (Canada data)

---

## 📥 Step 1: Clone or Create Project

### Option A: Clone from GitHub
```bash
git clone <your-repository-url>
cd climate-adaptive-crop-yield
```

### Option B: Create from Scratch
```bash
mkdir climate-adaptive-crop-yield
cd climate-adaptive-crop-yield
```

---

## 🔧 Step 2: Create Project Structure

```bash
# Run the setup script
python setup_project.py
```

This creates:
```
climate-adaptive-crop-yield/
├── data/
│   ├── raw/
│   └── processed/
├── checkpoints/
├── results/
│   ├── figures/
│   └── metrics/
└── src/
```

---

## 📦 Step 3: Install Dependencies

### Create Virtual Environment (Recommended)

**On Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**On macOS/Linux:**
```bash
python -m venv venv
source venv/bin/activate
```

### Install Required Packages
```bash
pip install -r requirements.txt
```

This installs:
- torch (PyTorch)
- numpy
- pandas
- scikit-learn
- matplotlib
- seaborn
- tqdm

---

## 📊 Step 4: Add Your Data Files

Place your CSV files in the `data/raw/` folder:

```bash
data/raw/
├── crop_yield.csv                                    # India dataset
└── enhanced_canadian_farm_production_dataset.csv     # Canada dataset
```

### India Dataset Expected Columns:
- State
- District (optional)
- Crop_Year
- Season
- Crop
- Area
- Production
- Yield

### Canada Dataset Expected Columns:
- year
- province
- crop_type
- average_yield_kg_per_hectare
- (plus other features like rainfall, temperature, etc.)

---

## 🎬 Step 5: Run the Complete Pipeline

### Option A: Run Everything at Once
```bash
python run_all.py
```

This will automatically execute all 4 steps in sequence.

### Option B: Run Step by Step

**Step 1: Preprocess Data**
```bash
python src/01_preprocess_data.py
```
- Loads and cleans both datasets
- Creates time sequences
- Normalizes features
- Splits into train/val/test
- Output: `data/processed/*.npz` files

**Step 2: Train Baseline Model**
```bash
python src/02_train_baseline.py
```
- Trains LSTM with Attention on India data
- Monitors validation performance
- Saves best model
- Output: `checkpoints/baseline_best.pt`
- Expected time: 10-20 minutes (depends on data size)

**Step 3: Meta-Learning Training**
```bash
python src/03_train_maml.py
```
- Meta-trains using Reptile algorithm
- Tests adaptation to Canada
- Compares zero-shot vs few-shot
- Output: `checkpoints/meta_model_final.pt`
- Expected time: 15-30 minutes

**Step 4: Generate Visualizations**
```bash
python src/04_visualize_results.py
```
- Creates all plots and figures
- Generates summary report
- Output: `results/figures/*.png` and `results/metrics/*.txt`

---

## 📈 Expected Runtime

| Step | Description | Typical Time |
|------|-------------|--------------|
| 1 | Data Preprocessing | 2-5 minutes |
| 2 | Baseline Training | 10-20 minutes |
| 3 | Meta-Learning | 15-30 minutes |
| 4 | Visualization | 1-2 minutes |
| **Total** | | **~30-60 minutes** |

*Note: Times vary based on:*
- Dataset size
- CPU/GPU availability
- System specifications

---

## 🎯 Verification Checklist

After running, verify these files exist:

### ✅ Data Files
- [ ] `data/processed/train.npz`
- [ ] `data/processed/val.npz`
- [ ] `data/processed/test.npz`
- [ ] `data/processed/metadata.pkl`

### ✅ Model Checkpoints
- [ ] `checkpoints/baseline_best.pt`
- [ ] `checkpoints/baseline_final.pt`
- [ ] `checkpoints/meta_model_final.pt`

### ✅ Results
- [ ] `results/figures/baseline_training_history.png`
- [ ] `results/figures/meta_training_progress.png`
- [ ] `results/figures/canada_adaptation.png`
- [ ] `results/figures/meta_learning_concept.png`
- [ ] `results/metrics/baseline_history.json`
- [ ] `results/metrics/meta_learning_results.json`
- [ ] `results/metrics/summary_report.txt`

---

## 🐛 Troubleshooting

### Problem: "ModuleNotFoundError"
**Solution:**
```bash
pip install -r requirements.txt
# Or install specific package:
pip install torch numpy pandas
```

### Problem: "FileNotFoundError: crop_yield.csv"
**Solution:**
- Ensure CSV files are in `data/raw/`
- Check exact filenames match

### Problem: CUDA Out of Memory
**Solution:**
- Edit training scripts, reduce batch_size:
  ```python
  batch_size=16  # Instead of 32
  ```

### Problem: Poor Results on Canada
**Solution:**
Try adjusting hyperparameters in `src/03_train_maml.py`:
```python
k_support = 10      # More support samples
inner_steps = 10    # More adaptation steps
inner_lr = 5e-3     # Different learning rate
```

### Problem: Slow Training
**Solutions:**
1. Use GPU if available:
   ```bash
   pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
   ```

2. Reduce epochs:
   ```python
   epochs = 30  # Instead of 50
   ```

3. Reduce meta_epochs:
   ```python
   meta_epochs = 10  # Instead of 20
   ```

---

## 📊 Interpreting Results

### 1. Baseline Training History
Look at `baseline_training_history.png`:
- **RMSE should decrease** over epochs
- **R² should increase** (closer to 1.0 is better)
- **Validation curve should follow training** (no huge gap = not overfitting)

### 2. Meta-Learning Progress
Look at `meta_training_progress.png`:
- **Query RMSE should decrease** over meta-epochs
- Shows model learning to adapt quickly

### 3. Canada Adaptation
Look at `canada_adaptation.png`:
- **Left plot**: Compare zero-shot vs few-shot bars
- **Right plot**: Positive percentages = improvement
- **Key insight**: Few-shot should be better than zero-shot

### 4. Summary Report
Read `summary_report.txt`:
- Average improvement percentage
- Per-region breakdown
- Overall findings

---

## 🎓 For Your TA Presentation

### Key Points to Demonstrate:

1. **Problem Statement**
   - Traditional models fail on new countries
   - Need for climate-adaptive models

2. **Solution**
   - Meta-learning with Reptile
   - Learns to adapt quickly with few samples

3. **Results**
   - Show `canada_adaptation.png`
   - Highlight improvement percentages
   - Explain zero-shot vs few-shot

4. **Technical Depth**
   - LSTM architecture with attention
   - Reptile meta-learning algorithm
   - Multi-modal data fusion

5. **Real-World Impact**
   - Helps farmers in new regions
   - Reduces data collection needs
   - Climate change adaptation

---

## 🚀 Quick Demo Script

```bash
# 1. Show project structure
ls -R

# 2. Run preprocessing
python src/01_preprocess_data.py

# 3. Show processed data
ls data/processed/

# 4. Run baseline training (can stop early for demo)
python src/02_train_baseline.py

# 5. Run meta-learning
python src/03_train_maml.py

# 6. Show results
python src/04_visualize_results.py

# 7. Open visualizations
# Show the PNG files in results/figures/
```

---

## 📧 Support

If you encounter any issues:

1. Check this troubleshooting guide
2. Verify all prerequisite steps
3. Check file paths and names
4. Contact team members:
   - Kirthan.G
   - K.Hariram
   - Karthikeyan.D
   - Neehar Tiwary

---

## ✨ Final Checklist Before Demo

- [ ] All dependencies installed
- [ ] Data files in place
- [ ] All 4 steps run successfully
- [ ] Visualizations generated
- [ ] Summary report reviewed
- [ ] Understand key metrics (RMSE, improvement %)
- [ ] Can explain meta-learning concept
- [ ] Know how to show adaptation to Canada

---

**You're all set! Good luck with your demonstration! 🎉**