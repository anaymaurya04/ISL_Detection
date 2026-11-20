"""
Landmark Preprocessing Utilities

Shared functions for MediaPipe hand landmark extraction and preprocessing.
These functions are used by both the dataset generation and inference pipelines.

IMPORTANT: The preprocessing algorithm must be identical in both pipelines.
Any changes here will affect both training and inference.
"""

import copy
import itertools
from typing import List, Tuple, Optional

import numpy as np


# Label mapping (VERIFIED)
# Index 0-8: digits 1-9
# Index 9-34: letters A-Z
LABEL_MAPPING = [
    "1", "2", "3", "4", "5", "6", "7", "8", "9",
    "A", "B", "C", "D", "E", "F", "G", "H", "I", "J",
    "K", "L", "M", "N", "O", "P", "Q", "R", "S", "T",
    "U", "V", "W", "X", "Y", "Z"
]

NUM_CLASSES = len(LABEL_MAPPING)  # 35


def get_label_mapping() -> List[str]:
    """
    Get the verified label mapping.
    
    Returns:
        List of 35 labels in order: 1-9, A-Z
    """
    return LABEL_MAPPING.copy()


def get_num_classes() -> int:
    """
    Get the number of gesture classes.
    
    Returns:
        Number of classes (35)
    """
    return NUM_CLASSES


def calc_landmark_list(image: np.ndarray, landmarks: object) -> List[List[int]]:
    """
    Convert MediaPipe hand landmarks to pixel coordinates.
    
    Args:
        image: Input image (BGR format from OpenCV)
        landmarks: MediaPipe hand landmarks object
        
    Returns:
        List of [x, y] coordinates for 21 hand landmarks
        
    Example:
        >>> landmarks = calc_landmark_list(frame, hand_landmarks)
        >>> print(len(landmarks))  # 21 points
    """
    image_width, image_height = image.shape[1], image.shape[0]
    
    landmark_point = []
    
    # Extract 21 hand landmarks
    for _, landmark in enumerate(landmarks.landmark):
        landmark_x = min(int(landmark.x * image_width), image_width - 1)
        landmark_y = min(int(landmark.y * image_height), image_height - 1)
        
        landmark_point.append([landmark_x, landmark_y])
    
    return landmark_point


def pre_process_landmark(landmark_list: List[List[int]]) -> List[float]:
    """
    Normalize hand landmarks to relative coordinates.
    
    This function converts absolute pixel coordinates to:
    1. Relative coordinates (subtract wrist position)
    2. Flattened 1D array (42 values)
    3. Normalized values (divided by max absolute value)
    
    Args:
        landmark_list: List of 21 [x, y] coordinates
        
    Returns:
        List of 42 normalized float values
        
    Example:
        >>> processed = pre_process_landmark(landmark_list)
        >>> print(len(processed))  # 42 values
    """
    temp_landmark_list = copy.deepcopy(landmark_list)
    
    # Convert to relative coordinates (subtract wrist position)
    base_x, base_y = 0, 0
    for index, landmark_point in enumerate(temp_landmark_list):
        if index == 0:
            base_x, base_y = landmark_point[0], landmark_point[1]
        
        temp_landmark_list[index][0] = temp_landmark_list[index][0] - base_x
        temp_landmark_list[index][1] = temp_landmark_list[index][1] - base_y
    
    # Flatten to 1D array (21 points × 2 coordinates = 42 values)
    temp_landmark_list = list(
        itertools.chain.from_iterable(temp_landmark_list))
    
    # Normalize by maximum absolute value
    max_value = max(list(map(abs, temp_landmark_list)))
    
    def normalize_(n):
        return n / max_value if max_value > 0 else 0
    
    temp_landmark_list = list(map(normalize_, temp_landmark_list))
    
    return temp_landmark_list


def validate_landmark_list(landmark_list: List[List[int]]) -> bool:
    """
    Validate landmark list structure.
    
    Args:
        landmark_list: List of [x, y] coordinates
        
    Returns:
        True if valid, False otherwise
    """
    if not isinstance(landmark_list, list):
        return False
    
    if len(landmark_list) != 21:
        return False
    
    for point in landmark_list:
        if not isinstance(point, list) or len(point) != 2:
            return False
        if not all(isinstance(v, (int, float)) for v in point):
            return False
    
    return True


def validate_processed_landmark(processed: List[float]) -> bool:
    """
    Validate preprocessed landmark vector.
    
    Args:
        processed: List of 42 normalized float values
        
    Returns:
        True if valid, False otherwise
    """
    if not isinstance(processed, list):
        return False
    
    if len(processed) != 42:
        return False
    
    if not all(isinstance(v, (int, float)) for v in processed):
        return False
    
    # Check for NaN or Inf
    if any(np.isnan(v) or np.isinf(v) for v in processed):
        return False
    
    return True


def label_to_index(label: str) -> Optional[int]:
    """
    Convert label string to index.
    
    Args:
        label: Label string (e.g., "A", "1")
        
    Returns:
        Index (0-34) or None if invalid
    """
    try:
        return LABEL_MAPPING.index(label)
    except ValueError:
        return None


def index_to_label(index: int) -> Optional[str]:
    """
    Convert index to label string.
    
    Args:
        index: Index (0-34)
        
    Returns:
        Label string or None if invalid
    """
    if 0 <= index < NUM_CLASSES:
        return LABEL_MAPPING[index]
    return None
