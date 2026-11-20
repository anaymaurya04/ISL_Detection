"""
Model Training Pipeline

This script trains a neural network for ISL gesture classification.
It uses the keypoint.csv dataset and saves the trained model.

Usage:
    python train_model.py
    python train_model.py --data keypoint.csv --output model_trained.h5

Requirements:
    - TensorFlow/Keras
    - NumPy
    - pandas
    - scikit-learn
"""

import sys
import json
import logging
import argparse
from pathlib import Path
from datetime import datetime
from typing import Tuple, Dict, Any

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    confusion_matrix
)

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent))
from utils.landmark_utils import get_label_mapping, get_num_classes

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Fixed random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)


def load_data(csv_path: str) -> Tuple[np.ndarray, np.ndarray, LabelEncoder]:
    """
    Load and prepare data from CSV.
    
    Args:
        csv_path: Path to keypoint CSV file
        
    Returns:
        Tuple of (features, encoded_labels, label_encoder)
    """
    logger.info(f"Loading data from: {csv_path}")
    
    if not Path(csv_path).exists():
        raise FileNotFoundError(f"Dataset not found: {csv_path}")
    
    # Read CSV
    df = pd.read_csv(csv_path, header=None)
    logger.info(f"Loaded {len(df)} samples")
    
    # Separate features and labels
    X = df.iloc[:, 1:].values.astype(np.float32)
    y = df.iloc[:, 0].values
    
    # Validate features
    if X.shape[1] != 42:
        raise ValueError(f"Expected 42 features, got {X.shape[1]}")
    
    # Check for NaN/Inf
    if np.isnan(X).any() or np.isinf(X).any():
        logger.warning("Found NaN or Inf values in features, cleaning...")
        X = np.nan_to_num(X, nan=0.0, posinf=1.0, neginf=-1.0)
    
    # Encode labels
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)
    
    logger.info(f"Classes found: {le.classes_}")
    logger.info(f"Samples per class: {np.bincount(y_encoded)}")
    
    return X, y_encoded, le


def build_model(input_dim: int, num_classes: int) -> Any:
    """
    Build neural network architecture.
    
    Args:
        input_dim: Input feature dimension (42)
        num_classes: Number of output classes (35)
        
    Returns:
        Compiled Keras model
    """
    try:
        from tensorflow import keras
        from tensorflow.keras import layers
    except ImportError:
        raise ImportError(
            "TensorFlow is required for training. "
            "Install with: pip install tensorflow"
        )
    
    logger.info(f"Building model: {input_dim} -> {num_classes}")
    
    model = keras.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(1024, activation='relu', name='dense_18'),
        layers.Dropout(0.3),
        layers.Dense(632, activation='relu', name='dense_19'),
        layers.Dropout(0.3),
        layers.Dense(328, activation='relu', name='dense_20'),
        layers.Dropout(0.3),
        layers.Dense(152, activation='relu', name='dense_21'),
        layers.Dense(num_classes, activation='softmax', name='dense_22')
    ])
    
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    logger.info(f"Model parameters: {model.count_params():,}")
    
    return model


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    num_classes: int,
    epochs: int = 50,
    batch_size: int = 32
) -> Tuple[Any, Dict[str, Any]]:
    """
    Train the neural network.
    
    Args:
        X_train: Training features
        y_train: Training labels
        X_val: Validation features
        y_val: Validation labels
        num_classes: Number of output classes
        epochs: Maximum training epochs
        batch_size: Training batch size
        
    Returns:
        Tuple of (trained model, training history)
    """
    try:
        from tensorflow import keras
    except ImportError:
        raise ImportError("TensorFlow is required for training")
    
    logger.info(f"Training for {epochs} epochs with batch size {batch_size}")
    
    # Build model
    model = build_model(X_train.shape[1], num_classes)
    
    # Callbacks
    callbacks = [
        keras.callbacks.EarlyStopping(
            patience=10,
            restore_best_weights=True,
            monitor='val_loss'
        ),
        keras.callbacks.ReduceLROnPlateau(
            factor=0.5,
            patience=5,
            min_lr=1e-6,
            monitor='val_loss'
        )
    ]
    
    # Train
    history = model.fit(
        X_train, y_train,
        validation_data=(X_val, y_val),
        epochs=epochs,
        batch_size=batch_size,
        callbacks=callbacks,
        verbose=1
    )
    
    return model, history.history


def evaluate_model(
    model: Any,
    X_test: np.ndarray,
    y_test: np.ndarray,
    label_encoder: LabelEncoder,
    output_dir: str = "reports"
) -> Dict[str, Any]:
    """
    Evaluate model and generate metrics.
    
    Args:
        model: Trained Keras model
        X_test: Test features
        y_test: Test labels
        label_encoder: Fitted label encoder
        output_dir: Directory for output files
        
    Returns:
        Dictionary of evaluation metrics
    """
    logger.info("Evaluating model...")
    
    # Get predictions
    y_pred_proba = model.predict(X_test, verbose=0)
    y_pred = np.argmax(y_pred_proba, axis=1)
    
    # Calculate metrics
    metrics = {
        "accuracy": float(accuracy_score(y_test, y_pred)),
        "precision_macro": float(precision_score(y_test, y_pred, average='macro', zero_division=0)),
        "recall_macro": float(recall_score(y_test, y_pred, average='macro', zero_division=0)),
        "f1_macro": float(f1_score(y_test, y_pred, average='macro', zero_division=0)),
        "timestamp": datetime.now().isoformat(),
        "num_samples": len(y_test),
        "num_classes": len(label_encoder.classes_),
        "classes": label_encoder.classes_.tolist()
    }
    
    # Classification report
    report = classification_report(
        y_test, y_pred,
        target_names=label_encoder.classes_,
        zero_division=0
    )
    
    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    
    # Log results
    logger.info(f"Accuracy: {metrics['accuracy']:.4f}")
    logger.info(f"Precision (macro): {metrics['precision_macro']:.4f}")
    logger.info(f"Recall (macro): {metrics['recall_macro']:.4f}")
    logger.info(f"F1 (macro): {metrics['f1_macro']:.4f}")
    logger.info("\nClassification Report:")
    logger.info("\n" + report)
    
    # Save metrics
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    with open(output_path / "classification_report.txt", "w") as f:
        f.write(report)
    
    with open(output_path / "confusion_matrix.npy", "wb") as f:
        np.save(f, cm)
    
    logger.info(f"Metrics saved to {output_path}")
    
    return metrics


def main():
    """Main training pipeline."""
    parser = argparse.ArgumentParser(description='Train ISL gesture classifier')
    parser.add_argument('--data', type=str, default='keypoint.csv',
                        help='Path to keypoint CSV file')
    parser.add_argument('--output', type=str, default='model_trained.h5',
                        help='Output model file path')
    parser.add_argument('--epochs', type=int, default=50,
                        help='Maximum training epochs')
    parser.add_argument('--batch-size', type=int, default=32,
                        help='Training batch size')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Test set proportion')
    parser.add_argument('--val-size', type=float, default=0.1,
                        help='Validation set proportion (from training set)')
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("ISL Model Training Pipeline")
    logger.info("=" * 60)
    
    # Load data
    X, y, label_encoder = load_data(args.data)
    
    # Split data
    logger.info("Splitting data...")
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=RANDOM_SEED,
        stratify=y
    )
    
    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval, y_trainval,
        test_size=args.val_size,
        random_state=RANDOM_SEED,
        stratify=y_trainval
    )
    
    logger.info(f"Train: {len(X_train)} samples")
    logger.info(f"Validation: {len(X_val)} samples")
    logger.info(f"Test: {len(X_test)} samples")
    
    # Train model
    model, history = train_model(
        X_train, y_train,
        X_val, y_val,
        num_classes=get_num_classes(),
        epochs=args.epochs,
        batch_size=args.batch_size
    )
    
    # Evaluate model
    metrics = evaluate_model(model, X_test, y_test, label_encoder)
    
    # Save model
    logger.info(f"Saving model to: {args.output}")
    model.save(args.output)
    
    # Save label mapping
    label_mapping_path = Path(args.output).parent / "labels.json"
    label_mapping = {
        "label_to_index": {label: i for i, label in enumerate(label_encoder.classes_)},
        "index_to_label": {i: label for i, label in enumerate(label_encoder.classes_)},
        "classes": label_encoder.classes_.tolist()
    }
    
    with open(label_mapping_path, "w") as f:
        json.dump(label_mapping, f, indent=2)
    
    logger.info(f"Label mapping saved to: {label_mapping_path}")
    
    # Save training config
    config = {
        "random_seed": RANDOM_SEED,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "test_size": args.test_size,
        "val_size": args.val_size,
        "input_dim": X.shape[1],
        "num_classes": get_num_classes(),
        "timestamp": datetime.now().isoformat()
    }
    
    config_path = Path(args.output).parent / "training_config.json"
    with open(config_path, "w") as f:
        json.dump(config, f, indent=2)
    
    logger.info(f"Training config saved to: {config_path}")
    
    logger.info("=" * 60)
    logger.info("Training complete!")
    logger.info(f"Final accuracy: {metrics['accuracy']:.4f}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
