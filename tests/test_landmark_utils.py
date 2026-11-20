"""
ISL Detection Unit Tests

This module contains unit tests for the landmark preprocessing utilities.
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
    validate_landmark_list,
    validate_processed_landmark,
    get_label_mapping,
    get_num_classes,
    label_to_index,
    index_to_label,
    LABEL_MAPPING,
    NUM_CLASSES
)


class TestLabelMapping:
    """Tests for label mapping functions."""
    
    def test_get_label_mapping_returns_35_labels(self):
        """Label mapping should contain 35 labels."""
        mapping = get_label_mapping()
        assert len(mapping) == 35
    
    def test_label_mapping_starts_with_digits(self):
        """Label mapping should start with digits 1-9."""
        mapping = get_label_mapping()
        assert mapping[:9] == ['1', '2', '3', '4', '5', '6', '7', '8', '9']
    
    def test_label_mapping_ends_with_letters(self):
        """Label mapping should end with letters A-Z."""
        mapping = get_label_mapping()
        assert mapping[9:35] == list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')
    
    def test_get_num_classes_returns_35(self):
        """Number of classes should be 35."""
        assert get_num_classes() == 35
    
    def test_label_mapping_has_no_duplicates(self):
        """Label mapping should have no duplicates."""
        mapping = get_label_mapping()
        assert len(mapping) == len(set(mapping))
    
    def test_label_to_index_digit(self):
        """Digits should map to indices 0-8."""
        assert label_to_index('1') == 0
        assert label_to_index('9') == 8
    
    def test_label_to_index_letter(self):
        """Letters should map to indices 9-34."""
        assert label_to_index('A') == 9
        assert label_to_index('Z') == 34
    
    def test_label_to_index_invalid(self):
        """Invalid labels should return None."""
        assert label_to_index('AA') is None
        assert label_to_index('0') is None
        assert label_to_index('') is None
    
    def test_index_to_label_valid(self):
        """Valid indices should return correct labels."""
        assert index_to_label(0) == '1'
        assert index_to_label(9) == 'A'
        assert index_to_label(34) == 'Z'
    
    def test_index_to_label_invalid(self):
        """Invalid indices should return None."""
        assert index_to_label(-1) is None
        assert index_to_label(35) is None
        assert index_to_label(100) is None


class TestCalcLandmarkList:
    """Tests for calc_landmark_list function."""
    
    def test_returns_21_points(self):
        """Should return 21 landmark points."""
        mock_landmarks = create_mock_landmarks(num_points=21)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        result = calc_landmark_list(image, mock_landmarks)
        
        assert len(result) == 21
    
    def test_each_point_has_two_coordinates(self):
        """Each point should have [x, y] coordinates."""
        mock_landmarks = create_mock_landmarks(num_points=21)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        result = calc_landmark_list(image, mock_landmarks)
        
        for point in result:
            assert len(point) == 2
    
    def test_coordinates_within_image_bounds(self):
        """Coordinates should be within image bounds."""
        mock_landmarks = create_mock_landmarks(num_points=21)
        image = np.zeros((100, 100, 3), dtype=np.uint8)
        
        result = calc_landmark_list(image, mock_landmarks)
        
        for x, y in result:
            assert 0 <= x < 100
            assert 0 <= y < 100
    
    def test_different_image_sizes(self):
        """Should work with different image sizes."""
        mock_landmarks = create_mock_landmarks(num_points=21)
        
        for size in [(50, 50), (1920, 1080), (640, 480)]:
            image = np.zeros((size[1], size[0], 3), dtype=np.uint8)
            result = calc_landmark_list(image, mock_landmarks)
            assert len(result) == 21


class TestPreProcessLandmark:
    """Tests for pre_process_landmark function."""
    
    def test_output_length_is_42(self):
        """Output should have 42 values (21 points × 2 coordinates)."""
        landmark_list = [[10, 20], [30, 40], [50, 60]] * 7  # 21 points
        
        result = pre_process_landmark(landmark_list)
        
        assert len(result) == 42
    
    def test_first_point_is_origin(self):
        """First point (wrist) should be at origin after relative transformation."""
        # Create 21 independent points at the same position
        # After subtracting wrist, all points become (0, 0)
        landmark_list = [[100, 100] for _ in range(21)]
        
        result = pre_process_landmark(landmark_list)
        
        # All values should be 0 since all points are at the same position
        assert all(v == 0 for v in result)
    
    def test_values_are_normalized(self):
        """Values should be normalized to [-1, 1] range."""
        landmark_list = [[10, 20], [30, 40], [50, 60]] * 7
        
        result = pre_process_landmark(landmark_list)
        
        max_val = max(map(abs, result))
        assert max_val <= 1.0
    
    def test_relative_coordinates(self):
        """Coordinates should be relative to wrist position."""
        # Create 21 points with known offsets from wrist
        # Use list comprehension to create independent inner lists
        landmark_list = []
        for i in range(21):
            if i % 3 == 0:
                landmark_list.append([100, 100])  # wrist-like
            elif i % 3 == 1:
                landmark_list.append([110, 110])  # offset (10, 10)
            else:
                landmark_list.append([120, 120])  # offset (20, 20)
        
        result = pre_process_landmark(landmark_list)
        
        # After subtraction and flattening:
        # Points at wrist become (0, 0)
        # Points offset (10, 10) become (10, 10)
        # Points offset (20, 20) become (20, 20)
        # Max absolute value = 20
        # Normalized: wrist -> 0, offset 10 -> 0.5, offset 20 -> 1.0
        
        # Values should be normalized
        assert max(map(abs, result)) <= 1.0
        
        # Should have some zero values (wrist points) and some non-zero values
        assert 0 in result
        assert any(v != 0 for v in result)


class TestValidateLandmarkList:
    """Tests for validate_landmark_list function."""
    
    def test_valid_landmark_list(self):
        """Valid landmark list should pass validation."""
        landmark_list = [[10, 20], [30, 40]] * 10 + [[50, 60]]  # 21 points
        
        assert validate_landmark_list(landmark_list) is True
    
    def test_invalid_length(self):
        """Landmark list with wrong length should fail validation."""
        landmark_list = [[10, 20], [30, 40]] * 10  # 20 points
        
        assert validate_landmark_list(landmark_list) is False
    
    def test_invalid_point_format(self):
        """Landmark list with invalid point format should fail validation."""
        landmark_list = [[10, 20, 30]] * 21  # 3 coordinates instead of 2
        
        assert validate_landmark_list(landmark_list) is False
    
    def test_not_a_list(self):
        """Non-list input should fail validation."""
        assert validate_landmark_list("not a list") is False
        assert validate_landmark_list(123) is False


class TestValidateProcessedLandmark:
    """Tests for validate_processed_landmark function."""
    
    def test_valid_processed_landmark(self):
        """Valid processed landmark should pass validation."""
        processed = [0.0] * 42
        
        assert validate_processed_landmark(processed) is True
    
    def test_invalid_length(self):
        """Processed landmark with wrong length should fail validation."""
        processed = [0.0] * 41
        
        assert validate_processed_landmark(processed) is False
    
    def test_nan_values(self):
        """Processed landmark with NaN should fail validation."""
        processed = [0.0] * 41 + [float('nan')]
        
        assert validate_processed_landmark(processed) is False
    
    def test_inf_values(self):
        """Processed landmark with Inf should fail validation."""
        processed = [0.0] * 41 + [float('inf')]
        
        assert validate_processed_landmark(processed) is False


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


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
