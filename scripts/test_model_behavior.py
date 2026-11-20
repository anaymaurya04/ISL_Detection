"""
Model Behavior Test Script
Tests model inference to verify label mapping and behavior.
Uses h5py to load weights and numpy for inference (no TensorFlow required).
"""
import sys
import json
import numpy as np
from pathlib import Path
import h5py

def load_model_weights(model_path="model.h5"):
    """Load model weights from HDF5 file."""
    with h5py.File(model_path, 'r') as f:
        weights = {}
        if 'model_weights' in f:
            weights_group = f['model_weights']
            for layer_name in weights_group.keys():
                layer_group = weights_group[layer_name]
                if layer_name in layer_group:
                    layer_data = layer_group[layer_name]
                    kernel = None
                    bias = None
                    for tensor_name in layer_data.keys():
                        if 'kernel' in tensor_name:
                            kernel = layer_data[tensor_name][:]
                        elif 'bias' in tensor_name:
                            bias = layer_data[tensor_name][:]
                    if kernel is not None:
                        weights[layer_name] = {'kernel': kernel, 'bias': bias}
        return weights

def relu(x):
    """ReLU activation."""
    return np.maximum(0, x)

def softmax(x):
    """Softmax activation."""
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)

def forward_pass(weights, input_data):
    """Perform forward pass through the network."""
    x = input_data
    
    # Get layer names in order
    layer_names = sorted(weights.keys())
    
    for layer_name in layer_names:
        layer = weights[layer_name]
        kernel = layer['kernel']
        bias = layer['bias']
        
        # Linear transformation
        x = np.dot(x, kernel) + bias
        
        # Apply activation (ReLU for hidden layers, softmax for output)
        if layer_name != layer_names[-1]:  # Not output layer
            x = relu(x)
        else:  # Output layer
            x = softmax(x)
    
    return x

def test_model():
    """Test model with synthetic inputs."""
    print("Testing model behavior...")
    print("=" * 60)
    
    # Load weights
    print("\nLoading model weights...")
    weights = load_model_weights("model.h5")
    
    if not weights:
        print("ERROR: No weights loaded")
        return None
    
    print(f"Loaded {len(weights)} layers")
    for name, layer in weights.items():
        print(f"  {name}: kernel={layer['kernel'].shape}, bias={layer['bias'].shape}")
    
    # Test with zero input
    print("\n--- Test 1: Zero Input ---")
    zero_input = np.zeros((1, 42), dtype=np.float32)
    output = forward_pass(weights, zero_input)
    print(f"Input: {zero_input.shape}")
    print(f"Output: {output.shape}")
    print(f"Output probabilities: {output[0]}")
    print(f"Predicted class index: {np.argmax(output[0])}")
    print(f"Max probability: {output[0].max():.6f}")
    
    # Test with random input
    print("\n--- Test 2: Random Input ---")
    random_input = np.random.randn(1, 42).astype(np.float32)
    output = forward_pass(weights, random_input)
    print(f"Input: {random_input.shape}")
    print(f"Output: {output.shape}")
    print(f"Output probabilities: {output[0]}")
    print(f"Predicted class index: {np.argmax(output[0])}")
    print(f"Max probability: {output[0].max():.6f}")
    
    # Test with sample from dataset
    print("\n--- Test 3: Sample from Dataset ---")
    try:
        import csv
        with open('keypoint.csv', 'r') as f:
            reader = csv.reader(f)
            first_row = next(reader)
            label = first_row[0]
            features = [float(x) for x in first_row[1:]]
            sample_input = np.array([features], dtype=np.float32)
            
            output = forward_pass(weights, sample_input)
            print(f"Dataset label: {label}")
            print(f"Input: {sample_input.shape}")
            print(f"Output: {output.shape}")
            print(f"Output probabilities: {output[0]}")
            print(f"Predicted class index: {np.argmax(output[0])}")
            print(f"Max probability: {output[0].max():.6f}")
    except Exception as e:
        print(f"Could not load sample: {e}")
    
    # Test with multiple samples
    print("\n--- Test 4: Multiple Dataset Samples ---")
    try:
        samples = []
        labels = []
        with open('keypoint.csv', 'r') as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if i >= 10:  # First 10 samples
                    break
                labels.append(row[0])
                samples.append([float(x) for x in row[1:]])
        
        sample_inputs = np.array(samples, dtype=np.float32)
        outputs = forward_pass(weights, sample_inputs)
        
        print(f"Loaded {len(samples)} samples")
        for i, (label, output) in enumerate(zip(labels, outputs)):
            pred_idx = np.argmax(output)
            print(f"  Sample {i+1}: True={label}, Pred_idx={pred_idx}, Prob={output[pred_idx]:.4f}")
    except Exception as e:
        print(f"Could not test multiple samples: {e}")
    
    # Map indices to labels (both orderings)
    print("\n--- Test 5: Label Mapping Analysis ---")
    import string
    
    # Ordering 1: 1-9, A-Z (used in isl_detection.py)
    alphabet_1 = ['1','2','3','4','5','6','7','8','9'] + list(string.ascii_uppercase)
    
    # Ordering 2: A-Z, 1-9 (used in dataset_keypoint_generation.py)
    alphabet_2 = list(string.ascii_uppercase) + ['1','2','3','4','5','6','7','8','9']
    
    print("Ordering 1 (isl_detection.py): 1-9, A-Z")
    print(f"  Index 0 = '{alphabet_1[0]}', Index 9 = '{alphabet_1[9]}', Index 34 = '{alphabet_1[34]}'")
    
    print("Ordering 2 (dataset_keypoint_generation.py): A-Z, 1-9")
    print(f"  Index 0 = '{alphabet_2[0]}', Index 9 = '{alphabet_2[9]}', Index 34 = '{alphabet_2[34]}'")
    
    # Test which ordering makes sense for the dataset
    print("\n--- Test 6: Dataset Label Mapping ---")
    try:
        with open('keypoint.csv', 'r') as f:
            reader = csv.reader(f)
            dataset_labels = set()
            for row in reader:
                dataset_labels.add(row[0])
        
        print(f"Dataset labels: {sorted(dataset_labels)}")
        
        # Check which ordering contains these labels
        for i, label in enumerate(sorted(dataset_labels)):
            if label in alphabet_1:
                idx_1 = alphabet_1.index(label)
                print(f"  '{label}' -> Ordering 1 index: {idx_1}")
            if label in alphabet_2:
                idx_2 = alphabet_2.index(label)
                print(f"  '{label}' -> Ordering 2 index: {idx_2}")
    except Exception as e:
        print(f"Could not analyze dataset labels: {e}")
    
    return weights

if __name__ == "__main__":
    test_model()
