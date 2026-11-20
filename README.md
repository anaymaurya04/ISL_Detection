# ISL Detection

Indian Sign Language (ISL) Gesture Recognition System using Computer Vision and Deep Learning.

## Overview

This project provides real-time detection and classification of Indian Sign Language (ISL) gestures using webcam input. It combines MediaPipe hand detection with a trained neural network for gesture classification.

**Supported gestures:** 35 classes (digits 1-9, letters A-Z)

## Architecture

```
Webcam Input
    ↓
OpenCV (frame capture)
    ↓
MediaPipe Hands (21-point hand landmarks)
    ↓
Preprocessing (42D normalized feature vector)
    ↓
Neural Network (MLP classifier)
    ↓
Gesture Prediction
```

## Features

- Real-time ISL gesture detection via webcam
- 35 gesture classes (1-9, A-Z)
- Configurable confidence threshold
- Temporal smoothing for stable predictions
- FPS benchmarking
- Comprehensive test suite

## Installation

### Prerequisites

- Python 3.9-3.11 (TensorFlow does not support Python 3.14)
- Webcam
- TensorFlow
- OpenCV
- MediaPipe

### Setup

```bash
# Clone the repository
git clone https://github.com/anaymaurya04/ISL_Detection.git
cd ISL_Detection

# Create and activate virtual environment (recommended)
python -m venv venv310
.\venv310\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Install development dependencies (optional)
pip install -r requirements-dev.txt
```

## Usage

### Basic Usage

```bash
# Ensure virtual environment is active
.\venv310\Scripts\activate

# Run with default settings (camera 0)
python isl_detection.py

# Run with specific camera
python isl_detection.py --camera 1

# Run with custom model
python isl_detection.py --model path/to/model.h5

# Run with custom confidence threshold
python isl_detection.py --confidence 0.7
```

### Command-Line Options

| Option | Default | Description |
|--------|---------|-------------|
| `--model`, `-m` | `model.h5` | Path to trained model file |
| `--camera`, `-c` | `0` | Camera index |
| `--confidence` | `0.6` | Detection confidence threshold |
| `--width` | `1280` | Camera frame width |
| `--height` | `720` | Camera frame height |
| `--no-flip` | `false` | Disable horizontal flip |
| `--verbose`, `-v` | `false` | Enable verbose logging |

### Keyboard Controls

| Key | Action |
|-----|--------|
| ESC | Exit application |
| R | Reset prediction history |

## Training

### Prerequisites

- Complete dataset with all 35 classes
- TensorFlow installed

### Training a Model

```bash
# Ensure virtual environment is active
.\venv310\Scripts\activate

# Train with default settings
python train_model.py

# Train with custom settings
python train_model.py --data keypoint.csv --epochs 100 --batch-size 64
```

### Training Options

| Option | Default | Description |
|--------|---------|-------------|
| `--data` | `keypoint.csv` | Path to keypoint CSV file |
| `--output` | `model_trained.h5` | Output model file path |
| `--epochs` | `50` | Maximum training epochs |
| `--batch-size` | `32` | Training batch size |
| `--test-size` | `0.2` | Test set proportion |
| `--val-size` | `0.1` | Validation set proportion |

### Evaluation

```bash
# Ensure virtual environment is active
.\venv310\Scripts\activate

# Evaluate trained model
python evaluate_model.py --model model.h5 --data keypoint.csv
```

## Project Structure

```
ISL_Detection/
├── isl_detection.py              # Main detection script
├── dataset_keypoint_generation.py # Dataset preprocessing
├── train_model.py                # Model training
├── evaluate_model.py             # Model evaluation
├── model.h5                      # Pre-trained model
├── keypoint.csv                  # Training data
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
└── docs/                         # Documentation
```

## Model

### Architecture

The model is a Multi-Layer Perceptron (MLP) with the following architecture:

| Layer | Type | Input | Output | Parameters |
|-------|------|-------|--------|------------|
| dense_18 | Dense + ReLU | 42 | 1024 | 43,048 |
| dense_19 | Dense + ReLU | 1024 | 632 | 647,784 |
| dense_20 | Dense + ReLU | 632 | 328 | 207,584 |
| dense_21 | Dense + ReLU | 328 | 152 | 49,976 |
| dense_22 | Dense + Softmax | 152 | 35 | 5,355 |
| **Total** | | | | **954,819** |

### Input

- 42-dimensional feature vector
- Derived from 21 hand landmarks × 2 coordinates (x, y)
- Normalized to [-1, 1] range

### Output

- 35-class probability distribution
- Classes: 1-9, A-Z
- Label mapping verified through inference tests

## Testing

```bash
# Ensure virtual environment is active
.\venv310\Scripts\activate

# Run all tests
python -m pytest tests/ -v

# Run with coverage
python -m pytest tests/ -v --cov=utils --cov-report=term-missing
```

### Test Coverage

- 33 unit tests
- Label mapping tests
- Landmark preprocessing tests
- Integration tests
- Dataset validation tests

## Performance

### Benchmarking

```bash
# Ensure virtual environment is active
.\venv310\Scripts\activate

# Run performance benchmark
python benchmarks/performance.py

# Benchmark with custom settings
python benchmarks/performance.py --model model.h5 --frames 200
```

### Expected Performance

- MediaPipe processing: ~10-20ms per frame
- Model inference: ~5-15ms per frame
- Overall FPS: ~20-40 FPS (depending on hardware)

## Dataset

### Format

- CSV file with 43 columns
- Column 1: Label (A-Z, 1-9)
- Columns 2-43: 42 normalized landmark values

### Statistics

- Total samples: 59,915
- Classes: 35 (1-9, A-Z)
- Features: 42
- Feature range: [-1.0, 1.0]
- Samples per class: 569-2,400 (varies)

## Limitations

1. **Signer independence:** Not guaranteed
2. **Lighting sensitivity:** MediaPipe performance varies with lighting
3. **Background sensitivity:** Complex backgrounds may affect detection
4. **Single/two-hand:** Limited to 2 hands maximum
5. **Class imbalance:** Some classes have fewer samples than others

## Future Improvements

1. Data augmentation for better generalization
2. Multi-hand gesture support
3. Real-time performance optimization
4. Mobile deployment
5. Address class imbalance

## License

This project is licensed under the MIT License.

## Acknowledgments

- [MediaPipe](https://mediapipe.dev/) for hand detection
- [TensorFlow](https://www.tensorflow.org/) for ML framework
- [OpenCV](https://opencv.org/) for video processing
