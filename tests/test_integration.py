"""
ISL Detection Integration Tests

This module contains integration tests for the model inference pipeline.
"""

import sys
import pytest
import numpy as np
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from utils.landmark_utils import (
    calc_landmark_list,
    pre_process_landmark,
    get_label_mapping,
    get_num_classes
)


class TestPreprocessingPipeline:
    """Tests for the complete preprocessing pipeline."""
    
    def test_preprocessing_produces_42_features(self):
        """Preprocessing should produce exactly 42 features."""
        mock_landmarks = create_mock_landmarks(num_points=21)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        landmark_list = calc_landmark_list(image, mock_landmarks)
        processed = pre_process_landmark(landmark_list)
        
        assert len(processed) == 42
    
    def test_preprocessing_is_deterministic(self):
        """Same input should produce same output."""
        mock_landmarks = create_mock_landmarks(num_points=21)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        landmark_list1 = calc_landmark_list(image, mock_landmarks)
        processed1 = pre_process_landmark(landmark_list1)
        
        landmark_list2 = calc_landmark_list(image, mock_landmarks)
        processed2 = pre_process_landmark(landmark_list2)
        
        assert processed1 == processed2
    
    def test_preprocessing_with_different_hand_positions(self):
        """Preprocessing should work with different hand positions."""
        # Different hand positions
        positions = [
            (0.5, 0.5),  # center
            (0.2, 0.2),  # top-left
            (0.8, 0.8),  # bottom-right
        ]
        
        for x, y in positions:
            mock_landmarks = create_mock_landmarks_with_position(x, y)
            image = np.zeros((100, 100, 3), dtype=np.uint8)
            
            landmark_list = calc_landmark_list(image, mock_landmarks)
            processed = pre_process_landmark(landmark_list)
            
            assert len(processed) == 42
            assert all(isinstance(v, float) for v in processed)


class TestModelInputFormat:
    """Tests for model input format."""
    
    def test_input_shape_is_correct(self):
        """Input to model should be (1, 42)."""
        mock_landmarks = create_mock_landmarks(num_points=21)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        landmark_list = calc_landmark_list(image, mock_landmarks)
        processed = pre_process_landmark(landmark_list)
        
        input_data = np.array([processed], dtype=np.float32)
        
        assert input_data.shape == (1, 42)
    
    def test_input_dtype_is_float32(self):
        """Input should be float32 for TensorFlow."""
        mock_landmarks = create_mock_landmarks(num_points=21)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        landmark_list = calc_landmark_list(image, mock_landmarks)
        processed = pre_process_landmark(landmark_list)
        
        input_data = np.array([processed], dtype=np.float32)
        
        assert input_data.dtype == np.float32


@pytest.mark.skipif(
    not Path("keypoint.csv").exists(),
    reason="keypoint.csv is not committed; regenerate it with dataset_keypoint_generation.py"
)
class TestDatasetValidation:
    """Tests for dataset validation."""
    
    def test_csv_exists(self):
        """keypoint.csv should exist."""
        csv_path = Path("keypoint.csv")
        assert csv_path.exists(), f"Dataset not found: {csv_path}"
    
    def test_csv_has_correct_format(self):
        """CSV should have label + 42 features per row."""
        import csv
        
        with open("keypoint.csv", "r", encoding="utf-8-sig") as f:
            reader = csv.reader(f)
            for i, row in enumerate(reader):
                if i >= 10:  # Check first 10 rows
                    break
                
                # Should have 43 columns (1 label + 42 features)
                assert len(row) == 43, f"Row {i} has {len(row)} columns, expected 43"
                
                # Label should be a string
                label = row[0]
                assert isinstance(label, str)
                assert len(label) == 1
                
                # Features should be numeric
                features = row[1:]
                for j, feat in enumerate(features):
                    try:
                        float(feat)
                    except ValueError:
                        pytest.fail(f"Row {i}, feature {j} is not numeric: {feat}")


def create_mock_landmarks(num_points: int = 21):
    """Create mock MediaPipe landmarks for testing."""
    class MockLandmark:
        def __init__(self, x, y, z=0):
            self.x = x
            self.y = y
            self.z = z
    
    class MockLandmarks:
        def __init__(self):
            self.landmark = [MockLandmark(i/num_points, i/num_points) 
                           for i in range(num_points)]
    
    return MockLandmarks()


def create_mock_landmarks_with_position(center_x: float, center_y: float, num_points: int = 21):
    """Create mock MediaPipe landmarks at a specific position."""
    class MockLandmark:
        def __init__(self, x, y, z=0):
            self.x = x
            self.y = y
            self.z = z
    
    class MockLandmarks:
        def __init__(self):
            # Create landmarks spread around the center position
            self.landmark = []
            for i in range(num_points):
                # Offset from center
                offset_x = (i - num_points//2) * 0.01
                offset_y = (i - num_points//2) * 0.01
                x = max(0, min(1, center_x + offset_x))
                y = max(0, min(1, center_y + offset_y))
                self.landmark.append(MockLandmark(x, y))
    
    return MockLandmarks()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
