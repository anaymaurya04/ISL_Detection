"""
Model Inspection Script (h5py-based)
Analyzes model.h5 using h5py to report structure without requiring TensorFlow.
"""
import sys
import json
from pathlib import Path
import h5py
import numpy as np

def inspect_model_h5(model_path="model.h5"):
    """Inspect Keras model using h5py."""
    print(f"Inspecting model: {model_path}")
    print("=" * 60)
    
    if not Path(model_path).exists():
        print(f"ERROR: Model file not found: {model_path}")
        return None
    
    results = {
        "model_path": str(model_path),
        "file_size_mb": Path(model_path).stat().st_size / (1024 * 1024),
        "format": "Keras HDF5",
        "groups": [],
        "layers": [],
        "input_shape": None,
        "output_shape": None,
        "total_params": 0,
        "trainable_params": 0
    }
    
    try:
        with h5py.File(model_path, 'r') as f:
            print(f"\n--- File Info ---")
            print(f"File size: {results['file_size_mb']:.2f} MB")
            
            # List top-level groups
            print(f"\n--- Top-level Groups ---")
            for key in f.keys():
                print(f"  /{key}")
                results["groups"].append(key)
            
            # Model configuration
            if 'model_config' in f:
                print(f"\n--- Model Configuration ---")
                config_group = f['model_config']
                
                # Try to read as JSON
                if hasattr(config_group, 'attrs'):
                    for attr_name in config_group.attrs.keys():
                        attr_value = config_group.attrs[attr_name]
                        if isinstance(attr_value, str) and len(attr_value) < 500:
                            print(f"  {attr_name}: {attr_value[:200]}...")
                        else:
                            print(f"  {attr_name}: [{type(attr_value).__name__}]")
            
            # Weights
            if 'model_weights' in f:
                print(f"\n--- Model Weights ---")
                weights_group = f['model_weights']
                
                def count_params(group):
                    total = 0
                    for key in group.keys():
                        item = group[key]
                        if isinstance(item, h5py.Dataset):
                            total += item.size
                        elif isinstance(item, h5py.Group):
                            total += count_params(item)
                    return total
                
                total_params = count_params(weights_group)
                results["total_params"] = total_params
                print(f"Total parameters: {total_params:,}")
                
                # List weight tensors
                def list_tensors(group, prefix=""):
                    tensors = []
                    for key in group.keys():
                        item = group[key]
                        full_path = f"{prefix}/{key}" if prefix else key
                        if isinstance(item, h5py.Dataset):
                            tensors.append({
                                "name": full_path,
                                "shape": list(item.shape),
                                "dtype": str(item.dtype)
                            })
                            print(f"  {full_path}: shape={item.shape}, dtype={item.dtype}")
                        elif isinstance(item, h5py.Group):
                            tensors.extend(list_tensors(item, full_path))
                    return tensors
                
                print("\nWeight tensors:")
                results["weight_tensors"] = list_tensors(weights_group)
            
            # Training config
            if 'training_config' in f:
                print(f"\n--- Training Configuration ---")
                training_group = f['training_config']
                if hasattr(training_group, 'attrs'):
                    for attr_name in training_group.attrs.keys():
                        attr_value = training_group.attrs[attr_name]
                        if isinstance(attr_value, str):
                            # Try to parse JSON
                            try:
                                config = json.loads(attr_value)
                                print(f"  {attr_name}: [JSON config]")
                                if 'loss' in config:
                                    print(f"    Loss: {config['loss']}")
                                if 'optimizer' in config:
                                    print(f"    Optimizer: {config['optimizer']}")
                                if 'metrics' in config:
                                    print(f"    Metrics: {config['metrics']}")
                            except json.JSONDecodeError:
                                print(f"  {attr_name}: {attr_value[:200]}")
                        else:
                            print(f"  {attr_name}: [{type(attr_value).__name__}]")
            
            # Try to extract architecture from model_config
            if 'model_config' in f:
                config_group = f['model_config']
                if hasattr(config_group, 'attrs'):
                    for attr_name in config_group.attrs.keys():
                        attr_value = config_group.attrs[attr_name]
                        if isinstance(attr_value, str):
                            try:
                                config = json.loads(attr_value)
                                if 'config' in config:
                                    model_config = config['config']
                                    print(f"\n--- Model Architecture ---")
                                    if 'layers' in model_config:
                                        print(f"Number of layers: {len(model_config['layers'])}")
                                        for i, layer in enumerate(model_config['layers']):
                                            layer_name = layer.get('config', {}).get('name', f'layer_{i}')
                                            layer_class = layer.get('class_name', 'Unknown')
                                            print(f"  Layer {i}: {layer_name} ({layer_class})")
                                            
                                            # Extract output shape for Dense layers
                                            if layer_class == 'Dense':
                                                config = layer.get('config', {})
                                                units = config.get('units', 'unknown')
                                                activation = config.get('activation', 'unknown')
                                                print(f"    Units: {units}, Activation: {activation}")
                                            
                                            results["layers"].append({
                                                "index": i,
                                                "name": layer_name,
                                                "class": layer_class,
                                                "config": layer.get('config', {})
                                            })
                            except json.JSONDecodeError:
                                pass
            
            # Try to determine input/output shapes
            # Look for batch_input_shape in first layer and output shape in last layer
            if results["layers"]:
                first_layer = results["layers"][0]
                last_layer = results["layers"][-1]
                
                # Get input shape from first layer
                if 'batch_input_shape' in first_layer.get('config', {}):
                    results["input_shape"] = first_layer['config']['batch_input_shape']
                    print(f"\nInput shape: {results['input_shape']}")
                
                # Get output units from last Dense layer
                for layer in reversed(results["layers"]):
                    if layer['class'] == 'Dense':
                        results["output_shape"] = [None, layer['config'].get('units', 'unknown')]
                        print(f"Output shape: {results['output_shape']}")
                        break
    
    except Exception as e:
        print(f"ERROR: {e}")
        import traceback
        traceback.print_exc()
        return None
    
    # Save results
    output_path = Path("reports/model_inspection.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2, default=str)
    print(f"\nResults saved to: {output_path}")
    
    return results

if __name__ == "__main__":
    model_path = sys.argv[1] if len(sys.argv) > 1 else "model.h5"
    inspect_model_h5(model_path)
