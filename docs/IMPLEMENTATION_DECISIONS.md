# ISL Detection - Implementation Decisions

**Date:** September 14, 2026
**Status:** PENDING REVIEW

---

## Decision Log

### 1. Project Structure

**Decision:** KEEP current structure with modifications

**Reason:** The project is a simple webcam-based application. Current structure is appropriate for the use case.

**Modifications:**
- Add `utils/` module for shared functions
- Add `config.yaml` for externalized settings
- Add `requirements.txt` for dependency management
- Add `tests/` directory for test suite

### 2. Error Handling

**Decision:** IMPLEMENT basic error handling

**Reason:** Current scripts crash on camera issues or missing files. Basic error handling improves robustness.

**Scope:**
- Camera open failures
- Model loading failures
- Frame read failures
- KeyboardInterrupt handling

### 3. Configuration Management

**Decision:** IMPLEMENT YAML configuration file

**Reason:** Hardcoded values limit flexibility. External configuration allows easy tuning without code changes.

**Scope:**
- Camera settings (index, resolution, flip)
- MediaPipe settings (complexity, confidence thresholds)
- Model settings (path, input dimensions)
- Data settings (image directory, CSV path)

### 4. Code Deduplication

**Decision:** IMPLEMENT shared utility module

**Reason:** `calc_landmark_list()` and `pre_process_landmark()` are duplicated in both scripts. This creates maintenance burden and inconsistency risk.

**Scope:**
- Extract common functions to `utils/landmark_utils.py`
- Import in both scripts
- Maintain backward compatibility

### 5. Training Script

**Decision:** IMPLEMENT training script

**Reason:** No code exists to reproduce model training. This limits reproducibility and model improvement.

**Scope:**
- Load data from CSV
- Build model architecture
- Train with validation
- Save model and metrics

### 6. Model Evaluation

**Decision:** IMPLEMENT evaluation metrics

**Reason:** No performance metrics are reported. Cannot assess model quality without evaluation.

**Scope:**
- Accuracy, precision, recall, F1
- Confusion matrix
- Per-class metrics

### 7. Configuration File

**Decision:** REJECT Docker support

**Reason:** The application is a local OpenCV webcam application. Docker would introduce additional webcam/GUI complexity without providing meaningful value for the intended use case.

**Evidence:** Repository architecture and runtime requirements.

**Alternative:** Keep the application as a native Python desktop process.

### 8. Web Interface

**Decision:** DEFER web interface

**Reason:** The current use case is local webcam-based detection. A web interface adds complexity without clear benefit for the intended use case.

**Alternative:** Consider web interface only if deployment requirements change.

## Implementation Priority

### Phase 1: Foundation
1. requirements.txt
2. .gitignore
3. config.yaml
4. utils/ module
5. Error handling

### Phase 2: Core Improvements
1. Training script
2. Model evaluation
3. CLI arguments
4. Logging

### Phase 3: Quality & Testing
1. Type hints
2. Unit tests
3. Integration tests
4. Documentation

## Compatibility Notes

- All changes should preserve existing behavior unless intentional
- Class mapping must remain consistent
- Preprocessing pipeline must remain identical
- Model inference must produce same results

## Verification Requirements

After each phase:
1. Run existing functionality
2. Verify model produces same predictions
3. Test error handling scenarios
4. Update documentation
