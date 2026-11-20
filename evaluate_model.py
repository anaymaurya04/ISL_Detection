"""
Model Evaluation Script

This script evaluates a trained ISL gesture classifier and generates
comprehensive metrics and reports.

Usage:
    python evaluate_model.py
    python evaluate_model.py --model model.h5 --data keypoint.csv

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


def load_model(model_path: str) -> Any:
    """
    Load trained Keras model.
    
    Args:
        model_path: Path to saved model
        
    Returns:
        Loaded Keras model
    """
    logger.info(f"Loading model from: {model_path}")
    
    if not Path(model_path).exists():
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    try:
        from tensorflow import keras
        model = keras.models.load_model(model_path)
        logger.info(f"Model loaded successfully")
        logger.info(f"Input shape: {model.input_shape}")
        logger.info(f"Output shape: {model.output_shape}")
        return model
    except ImportError:
        raise ImportError(
            "TensorFlow is required for evaluation. "
            "Install with: pip install tensorflow"
        )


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
        "per_class_metrics": {},
        "timestamp": datetime.now().isoformat(),
        "num_samples": len(y_test),
        "num_classes": len(label_encoder.classes_),
        "classes": label_encoder.classes_.tolist()
    }
    
    # Per-class metrics
    for i, class_name in enumerate(label_encoder.classes_):
        class_mask = y_test == i
        pred_mask = y_pred == i
        
        if class_mask.sum() > 0:
            metrics["per_class_metrics"][class_name] = {
                "precision": float(precision_score(y_test == i, y_pred == i, zero_division=0)),
                "recall": float(recall_score(y_test == i, y_pred == i, zero_division=0)),
                "f1": float(f1_score(y_test == i, y_pred == i, zero_division=0)),
                "support": int(class_mask.sum())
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
    
    # Identify most confused pairs
    logger.info("\nMost Confused Class Pairs:")
    cm_normalized = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
    np.fill_diagonal(cm_normalized, 0)
    
    confused_pairs = []
    for i in range(len(label_encoder.classes_)):
        for j in range(len(label_encoder.classes_)):
            if i != j and cm_normalized[i, j] > 0.05:  # >5% confusion
                confused_pairs.append({
                    "true": label_encoder.classes_[i],
                    "predicted": label_encoder.classes_[j],
                    "rate": float(cm_normalized[i, j]),
                    "count": int(cm[i, j])
                })
    
    confused_pairs.sort(key=lambda x: x["rate"], reverse=True)
    for pair in confused_pairs[:5]:
        logger.info(
            f"  {pair['true']} -> {pair['predicted']}: "
            f"{pair['rate']:.2%} ({pair['count']} samples)"
        )
    
    metrics["confused_pairs"] = confused_pairs[:10]
    
    # Save metrics
    output_path = Path(output_dir)
    output_path.mkdir(parents=True, exist_ok=True)
    
    with open(output_path / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)
    
    with open(output_path / "classification_report.txt", "w") as f:
        f.write(report)
    
    with open(output_path / "confusion_matrix.npy", "wb") as f:
        np.save(f, cm)
    
    # Save confusion matrix as CSV for easy viewing
    cm_df = pd.DataFrame(
        cm,
        index=label_encoder.classes_,
        columns=label_encoder.classes_
    )
    cm_df.to_csv(output_path / "confusion_matrix.csv")
    
    logger.info(f"Metrics saved to {output_path}")
    
    return metrics


def main():
    """Main evaluation pipeline."""
    parser = argparse.ArgumentParser(description='Evaluate ISL gesture classifier')
    parser.add_argument('--model', type=str, default='model.h5',
                        help='Path to trained model file')
    parser.add_argument('--data', type=str, default='keypoint.csv',
                        help='Path to keypoint CSV file')
    parser.add_argument('--test-size', type=float, default=0.2,
                        help='Test set proportion')
    parser.add_argument('--output', type=str, default='reports',
                        help='Output directory for metrics')
    
    args = parser.parse_args()
    
    logger.info("=" * 60)
    logger.info("ISL Model Evaluation")
    logger.info("=" * 60)
    
    # Load data
    X, y, label_encoder = load_data(args.data)
    
    # Split data (same split as training for fair evaluation)
    _, X_test, _, y_test = train_test_split(
        X, y,
        test_size=args.test_size,
        random_state=RANDOM_SEED,
        stratify=y
    )
    
    logger.info(f"Test set: {len(X_test)} samples")
    
    # Load model
    model = load_model(args.model)
    
    # Evaluate
    metrics = evaluate_model(model, X_test, y_test, label_encoder, args.output)
    
    logger.info("=" * 60)
    logger.info("Evaluation complete!")
    logger.info(f"Final accuracy: {metrics['accuracy']:.4f}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()
