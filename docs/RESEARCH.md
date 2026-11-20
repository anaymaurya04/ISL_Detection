# ISL Detection - Research Findings

**Date:** September 14, 2026
**Status:** INITIAL RESEARCH

---

## Repository Findings

### Current State
- Two Python scripts: detection and dataset generation
- Pre-trained model (model.h5) without training code
- No requirements.txt
- No error handling
- Duplicated functions between scripts

### Code Quality Issues
1. Duplicated `calc_landmark_list()` and `pre_process_landmark()` functions
2. No type hints
3. No docstrings
4. No logging
5. Hardcoded paths and parameters

## Computer Vision Findings

### MediaPipe Hands Usage
- **Current configuration:** 2 hands, 0.5 detection confidence, 0.5 tracking confidence
- **Landmarks:** 21 points per hand
- **Preprocessing:** Relative coordinate normalization

### Feature Engineering
- **Input:** 42-dimensional vector (21 landmarks × 2 coordinates)
- **Normalization:** Relative to wrist position, scaled by max absolute value
- **Status:** Standard approach for hand landmark-based gesture recognition

## Machine Learning Findings

### Model Architecture
- **Type:** Unknown (needs inspection)
- **Input:** 42 features
- **Output:** 35 classes
- **Framework:** TensorFlow/Keras

### Training Data
- **Source:** Static image dataset
- **Size:** 7,669 samples (vs expected ~41,965)
- **Labels:** A-Z + 1-9

### Evaluation
- **Status:** No metrics reported
- **Risk:** Cannot assess model quality without evaluation

## Dependency Findings

### Required Packages
| Package | Version (Recommended) | Purpose |
|---------|----------------------|---------|
| Python | 3.7+ | Runtime |
| OpenCV | 4.x | Video capture |
| MediaPipe | 0.10+ | Hand detection |
| TensorFlow | 2.x | ML framework |
| NumPy | 1.21+ | Array operations |
| pandas | 1.3+ | Data manipulation |

### Compatibility Issues
- **Status:** UNKNOWN - needs verification
- **Risk:** Potential version conflicts

## Testing Findings

### Current State
- **Unit tests:** None
- **Integration tests:** None
- **Test coverage:** 0%

### Recommendations
- Add unit tests for landmark preprocessing
- Add integration tests for model inference
- Add dataset validation tests

## Documentation Findings

### Current State
- **README:** Basic (23 lines)
- **Code comments:** Minimal
- **API documentation:** None

### Missing Documentation
- Installation instructions
- Usage examples
- Configuration guide
- Training instructions
- Model architecture details

## Recommendations

### High Priority
1. Inspect model.h5 to verify architecture
2. Create requirements.txt
3. Add error handling
4. Extract common functions to module

### Medium Priority
1. Add training script
2. Add model evaluation metrics
3. Implement configuration file
4. Add command-line arguments

### Low Priority
1. Add type hints
2. Add docstrings
3. Create unit tests
4. Enhance documentation

## Uncertainties

1. **Model architecture:** Unknown until inspected
2. **Training methodology:** No training code available
3. **Class mapping:** Inferred from code, needs verification
4. **Dataset discrepancy:** 7,669 vs 41,965 expected samples

## Sources

- Code analysis of `isl_detection.py`
- Code analysis of `dataset_keypoint_generation.py`
- MediaPipe documentation (general knowledge)
- TensorFlow/Keras documentation (general knowledge)
