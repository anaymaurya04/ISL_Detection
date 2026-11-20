"""
Dataset Validation Script
Analyzes keypoint.csv and reports structure, quality issues, and statistics.
"""
import sys
import csv
import json
from pathlib import Path
from collections import Counter

def validate_dataset(csv_path="keypoint.csv"):
    """Validate and analyze the keypoint dataset."""
    print(f"Validating dataset: {csv_path}")
    print("=" * 60)
    
    if not Path(csv_path).exists():
        print(f"ERROR: Dataset file not found: {csv_path}")
        return None
    
    results = {
        "file_path": str(csv_path),
        "total_rows": 0,
        "valid_rows": 0,
        "malformed_rows": 0,
        "missing_values": 0,
        "wrong_feature_count": 0,
        "unknown_labels": 0,
        "duplicate_rows": 0,
        "empty_rows": 0,
        "class_distribution": {},
        "feature_stats": {},
        "issues": []
    }
    
    # Expected labels: 1-9, A-Z
    expected_labels = set([str(i) for i in range(1, 10)] + [chr(i) for i in range(65, 91)])
    expected_feature_count = 42
    
    rows = []
    labels = []
    features_list = []
    seen_rows = set()
    duplicates = []
    
    print("\n--- Reading Dataset ---")
    with open(csv_path, 'r', newline='') as f:
        reader = csv.reader(f)
        for row_idx, row in enumerate(reader, 1):
            results["total_rows"] += 1
            
            # Check for empty rows
            if not row or all(cell.strip() == '' for cell in row):
                results["empty_rows"] += 1
                results["issues"].append(f"Row {row_idx}: Empty row")
                continue
            
            # Check for missing values
            if any(cell.strip() == '' for cell in row):
                results["missing_values"] += 1
                results["issues"].append(f"Row {row_idx}: Missing values")
                continue
            
            # Check row length
            if len(row) != 1 + expected_feature_count:
                results["wrong_feature_count"] += 1
                results["issues"].append(
                    f"Row {row_idx}: Expected {1 + expected_feature_count} columns, got {len(row)}"
                )
                continue
            
            label = row[0]
            features = row[1:]
            
            # Check label validity
            if label not in expected_labels:
                results["unknown_labels"] += 1
                results["issues"].append(f"Row {row_idx}: Unknown label '{label}'")
                continue
            
            # Check for duplicates
            row_key = tuple(row)
            if row_key in seen_rows:
                results["duplicate_rows"] += 1
                duplicates.append(row_idx)
                continue
            seen_rows.add(row_key)
            
            # Convert features to float
            try:
                feature_values = [float(x) for x in features]
            except ValueError as e:
                results["issues"].append(f"Row {row_idx}: Invalid feature value: {e}")
                continue
            
            # Valid row
            results["valid_rows"] += 1
            labels.append(label)
            features_list.append(feature_values)
            rows.append(row)
    
    # Class distribution
    print("\n--- Class Distribution ---")
    label_counts = Counter(labels)
    results["class_distribution"] = dict(label_counts)
    
    for label in sorted(label_counts.keys()):
        count = label_counts[label]
        bar = '#' * (count // 50)
        print(f"{label:>3}: {count:>5} {bar}")
    
    print(f"\nTotal classes: {len(label_counts)}")
    print(f"Expected classes: {len(expected_labels)}")
    
    missing_classes = expected_labels - set(label_counts.keys())
    extra_classes = set(label_counts.keys()) - expected_labels
    if missing_classes:
        print(f"Missing classes: {sorted(missing_classes)}")
        results["issues"].append(f"Missing classes: {sorted(missing_classes)}")
    if extra_classes:
        print(f"Extra classes: {sorted(extra_classes)}")
        results["issues"].append(f"Extra classes: {sorted(extra_classes)}")
    
    # Feature statistics
    if features_list:
        import numpy as np
        features_array = np.array(features_list)
        
        print("\n--- Feature Statistics ---")
        results["feature_stats"] = {
            "min": float(features_array.min()),
            "max": float(features_array.max()),
            "mean": float(features_array.mean()),
            "std": float(features_array.std()),
            "nan_count": int(np.isnan(features_array).sum()),
            "inf_count": int(np.isinf(features_array).sum())
        }
        
        print(f"Min value:    {results['feature_stats']['min']:.6f}")
        print(f"Max value:    {results['feature_stats']['max']:.6f}")
        print(f"Mean value:   {results['feature_stats']['mean']:.6f}")
        print(f"Std value:    {results['feature_stats']['std']:.6f}")
        print(f"NaN count:    {results['feature_stats']['nan_count']}")
        print(f"Inf count:    {results['feature_stats']['inf_count']}")
        
        # Check for suspiciously identical samples
        unique_features = set(map(tuple, features_list))
        if len(unique_features) < len(features_list):
            identical = len(features_list) - len(unique_features)
            print(f"\nIdentical feature vectors: {identical}")
            results["issues"].append(f"Identical feature vectors: {identical}")
    
    # Summary
    print("\n" + "=" * 60)
    print("--- Validation Summary ---")
    print(f"Total rows:      {results['total_rows']}")
    print(f"Valid rows:      {results['valid_rows']}")
    print(f"Malformed rows:  {results['total_rows'] - results['valid_rows']}")
    print(f"Empty rows:      {results['empty_rows']}")
    print(f"Missing values:  {results['missing_values']}")
    print(f"Wrong features:  {results['wrong_feature_count']}")
    print(f"Unknown labels:  {results['unknown_labels']}")
    print(f"Duplicate rows:  {results['duplicate_rows']}")
    print(f"Unique classes:  {len(label_counts)}")
    
    if results["issues"]:
        print(f"\n--- Issues Found ({len(results['issues'])}) ---")
        for issue in results["issues"][:20]:  # Show first 20
            print(f"  - {issue}")
        if len(results["issues"]) > 20:
            print(f"  ... and {len(results['issues']) - 20} more")
    
    # Save results
    output_path = Path("reports/dataset_report.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    print(f"\nResults saved to: {output_path}")
    
    return results

if __name__ == "__main__":
    csv_path = sys.argv[1] if len(sys.argv) > 1 else "keypoint.csv"
    validate_dataset(csv_path)
