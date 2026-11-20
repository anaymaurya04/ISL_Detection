# ISL Detection - Model Analysis

**Date:** September 14, 2026
**Status:** PENDING INSPECTION

---

## Model File

- **Path:** `model.h5`
- **Format:** Keras HDF5
- **Size:** ~11 MB (estimated)

## Expected Characteristics

Based on code analysis in `isl_detection.py`:

| Property | Expected Value | Evidence |
|----------|----------------|----------|
| Input shape | (None, 42) | `df = pd.DataFrame(pre_processed_landmark_list).transpose()` → model.predict(df) |
| Output shape | (None, 35) | 35 classes in alphabet list |
| Architecture | Dense/MLP | Simple feedforward network expected for 42→35 mapping |
| Activation | Softmax | Multi-class classification |

## Inspection Required

- [ ] Load model and print summary
- [ ] Verify input shape
- [ ] Verify output shape
- [ ] Count parameters
- [ ] Document layer architecture
- [ ] Check optimizer state
- [ ] Check loss configuration

## Class Labels

**Inferred order (from code):**
```python
alphabet = ['1','2','3','4','5','6','7','8','9'] + list(string.ascii_uppercase)
# Results in: ['1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','I','J','K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z']
```

**Verification status:** INFERRED - needs verification against model output

## Preprocessing Pipeline

1. MediaPipe Hands detects 21 hand landmarks (x, y coordinates)
2. Convert to pixel coordinates
3. Convert to relative coordinates (subtract wrist position)
4. Flatten 21×2 = 42 values
5. Normalize by dividing by maximum absolute value
6. Feed 42-dimensional vector to model

## Notes

- Model appears to be a simple MLP classifier
- No CNN or recurrent layers expected given 42-dimensional input
- Training data discrepancy (7,669 vs 41,965 expected) suggests partial dataset
