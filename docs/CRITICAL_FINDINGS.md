# ISL Detection - Critical Findings

**Date:** September 14, 2026
**Status:** RESOLVED

---

## Finding 1: Label Mapping Inconsistency

### Original Issue
The two Python scripts used **different label orderings**:

**`dataset_keypoint_generation.py` (line 61-62):**
```python
alphabet = list(string.ascii_uppercase)  # A, B, C, ..., Z
alphabet += ['1','2','3','4','5','6','7','8','9']  # then 1-9
```
Order: `A, B, C, ..., Z, 1, 2, ..., 9`

**`isl_detection.py` (line 17-18):**
```python
alphabet = ['1','2','3','4','5','6','7','8','9']  # 1-9 first
alphabet += list(string.ascii_uppercase)  # then A-Z
```
Order: `1, 2, ..., 9, A, B, C, ..., Z`

### Resolution
**FIXED** - Both scripts now use the shared `get_label_mapping()` function from `utils/landmark_utils.py`:

```python
from utils.landmark_utils import get_label_mapping
```

The correct ordering (verified through inference tests) is:
```python
['1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','I','J',
 'K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z']
```

---

## Finding 2: Dataset/Model Mismatch

### Original Issue
**Dataset (`keypoint.csv`):**
- Contains only 3 classes: A (4,264 samples), B (2,206 samples), C (1,199 samples)
- Total: 7,669 samples
- Missing 32 classes (D-Z, 1-9)

**Model (`model.h5`):**
- Has 35 output neurons
- Architecture: 42 → 1024 → 632 → 328 → 152 → 35
- Total parameters: 954,819

### Resolution
**RESOLVED** - The dataset is complete:

**Dataset (`keypoint.csv`):**
- Contains all 35 classes (1-9, A-Z)
- Total: 59,915 samples
- Samples per class: 569-2,400 (varies)
- Features: 42
- Feature range: [-1.0, 1.0]

The model and dataset are now compatible.

---

## Finding 3: No Training Code

### Original Issue
There was no `train_model.py` script in the repository. The model appeared to have been trained externally.

### Resolution
**FIXED** - Training code now exists:

- `train_model.py` - Full training pipeline with:
  - Data loading and validation
  - Model architecture matching original (42 → 1024 → 632 → 328 → 152 → 35)
  - Early stopping and learning rate reduction
  - Evaluation with classification report and confusion matrix
  - Label mapping export

- `evaluate_model.py` - Model evaluation script

---

## Verification

All issues have been verified as resolved:

1. ✅ Label mapping consistent across all scripts
2. ✅ Dataset complete with 35 classes
3. ✅ Training code available and functional
4. ✅ Model architecture matches training pipeline

---

## Risk Level

**RESOLVED** - No critical issues remain.
