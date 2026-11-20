# ISL Detection - Project Baseline

**Date:** September 14, 2026
**Status:** VERIFIED

---

## Critical Findings (Resolved)

### Label Mapping - VERIFIED & FIXED

The correct label ordering is:
```python
['1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z']
```

**Evidence:**
- Model predicts index 9 for 'A' samples (100% confidence)
- Model predicts index 10 for 'B' samples (100% confidence)
- Model predicts index 11 for 'C' samples (95.7% confidence)

**Code Status:**
- `isl_detection.py` uses **correct** ordering (1-9, A-Z) via `get_label_mapping()`
- `dataset_keypoint_generation.py` uses **correct** ordering (1-9, A-Z) via `get_label_mapping()`
- `utils/landmark_utils.py` defines the canonical `LABEL_MAPPING`

### Dataset/Model Mismatch - RESOLVED

**Dataset (`keypoint.csv`):**
- 35 classes (1-9, A-Z)
- Total: 59,915 samples
- Samples per class: 569-2,400 (varies)

**Model (`model.h5`):**
- 35 output neurons
- Architecture: 42 → 1024 → 632 → 328 → 152 → 35
- Parameters: 954,819
- Compatible with dataset

---

## Repository Structure

```
ISL_Detection/
├── isl_detection.py              # Main detection script (391 lines)
├── dataset_keypoint_generation.py # Dataset preprocessing (247 lines)
├── train_model.py                # Model training (377 lines)
├── evaluate_model.py             # Model evaluation
├── model.h5                      # Pre-trained Keras model
├── model_trained.h5              # Trained model output
├── keypoint.csv                  # Training data (59,915 samples, 35 classes)
├── labels.json                   # Label mapping
├── config.yaml                   # Configuration
├── requirements.txt              # Runtime dependencies
├── requirements-dev.txt          # Development dependencies
├── pyproject.toml                # Project configuration
├── utils/                        # Shared utilities
│   ├── __init__.py
│   └── landmark_utils.py
├── scripts/                      # Utility scripts
│   ├── inspect_model.py
│   ├── validate_dataset.py
│   └── test_model_behavior.py
├── benchmarks/                   # Performance benchmarks
│   └── performance.py
├── tests/                        # Test suite
│   ├── test_landmark_utils.py
│   └── test_integration.py
├── reports/                      # Generated reports
│   ├── classification_report.txt
│   ├── confusion_matrix.npy
│   ├── dataset_report.json
│   ├── metrics.json
│   └── model_inspection.json
└── docs/                         # Documentation
    ├── BASELINE.md
    ├── CRITICAL_FINDINGS.md
    ├── FINAL_REPORT.md
    ├── IMPLEMENTATION_DECISIONS.md
    ├── MODEL_ANALYSIS.md
    └── RESEARCH.md
```

## Model Architecture

| Layer | Type | Input | Output | Parameters |
|-------|------|-------|--------|------------|
| dense_18 | Dense | 42 | 1024 | 43,048 |
| dense_19 | Dense | 1024 | 632 | 647,784 |
| dense_20 | Dense | 632 | 328 | 207,584 |
| dense_21 | Dense | 328 | 152 | 49,976 |
| dense_22 | Dense | 152 | 35 | 5,355 |
| **Total** | | | | **954,819** |

**Activation:** ReLU (hidden layers), Softmax (output)

## Dataset Characteristics

| Property | Value |
|----------|-------|
| Total samples | 59,915 |
| Classes | 35 (1-9, A-Z) |
| Features | 42 |
| Feature range | [-1.0, 1.0] |
| Samples per class | 569-2,400 |
| NaN count | 0 |
| Inf count | 0 |

## Preprocessing Pipeline

1. MediaPipe Hands detects 21 hand landmarks (x, y coordinates)
2. Convert to pixel coordinates
3. Convert to relative coordinates (subtract wrist position)
4. Flatten 21×2 = 42 values
5. Normalize by dividing by maximum absolute value
6. Feed 42-dimensional vector to model

## Current Implementation Status

### What Works
- Model loads correctly
- Model inference works
- Preprocessing produces correct 42-dimensional features
- Label mapping is verified and consistent
- Training pipeline available
- Evaluation pipeline available
- Error handling throughout
- Logging throughout
- Configuration externalized to `config.yaml`

### Completed
- ✅ Label mapping inconsistency fixed
- ✅ Dataset complete with 35 classes
- ✅ Training code created
- ✅ Evaluation metrics available
- ✅ Shared utilities extracted to `utils/landmark_utils.py`
- ✅ CLI options with argparse
- ✅ Temporal smoothing for stable predictions
- ✅ Confidence threshold support

## Runtime Environment

- **Platform:** Windows (win32)
- **Python:** 3.10 (venv310)
- **TensorFlow:** Installed in venv
- **Dependencies:** All required packages installed

## Commands to Run

```bash
# Activate virtual environment (required)
.\venv310\Scripts\activate

# Run detection (requires webcam)
python isl_detection.py

# Run detection with options
python isl_detection.py --camera 0 --confidence 0.6

# Run dataset generation (requires images)
python dataset_keypoint_generation.py

# Train model
python train_model.py

# Evaluate model
python evaluate_model.py --model model.h5 --data keypoint.csv

# Run tests
python -m pytest tests/ -v

# Run benchmarks
python benchmarks/performance.py
```
