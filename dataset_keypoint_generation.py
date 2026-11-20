"""
Dataset Keypoint Generation Script

This script processes static images to extract hand landmarks and save to CSV.
It uses MediaPipe HandLandmarker for landmark detection and preprocessing.

IMPORTANT: The label ordering must match the model's training order:
['1','2','3','4','5','6','7','8','9','A','B','C','D','E','F','G','H','I','J',
 'K','L','M','N','O','P','Q','R','S','T','U','V','W','X','Y','Z']

Usage:
    python dataset_keypoint_generation.py

Note: This script requires:
- OpenCV
- MediaPipe
- Images in images/data/<LETTER>/<N>.jpg format
"""

import sys
import csv
import logging
import urllib.request
from pathlib import Path
from typing import List, Optional

import cv2
import mediapipe as mp
import numpy as np

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent))
from utils.landmark_utils import calc_landmark_list, pre_process_landmark

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# MediaPipe task API
BaseOptions = mp.tasks.BaseOptions
HandLandmarker = mp.tasks.vision.HandLandmarker
HandLandmarkerOptions = mp.tasks.vision.HandLandmarkerOptions
VisionRunningMode = mp.tasks.vision.RunningMode


def logging_csv(letter: str, landmark_list: List[float], csv_path: str = 'keypoint.csv'):
    """
    Write landmark data to CSV file.
    
    Args:
        letter: Gesture label (e.g., 'A', '1')
        landmark_list: List of 42 normalized landmark values
        csv_path: Path to CSV file
    """
    try:
        with open(csv_path, 'a', newline="") as f:
            writer = csv.writer(f)
            writer.writerow([letter, *landmark_list])
    except Exception as e:
        logger.error(f"Failed to write to CSV: {e}")
        raise


def get_label_mapping() -> List[str]:
    """
    Get the verified label mapping.
    
    Returns:
        List of 35 labels in order: 1-9, A-Z
    """
    # CRITICAL: This order must match the model's training order
    # Verified through inference tests on 2026-09-14
    return ['1','2','3','4','5','6','7','8','9'] + list('ABCDEFGHIJKLMNOPQRSTUVWXYZ')


def generate_file_list(image_dir: str = 'images/data/', images_per_class: int = 1200) -> List[str]:
    """
    Generate list of image file paths.
    
    Args:
        image_dir: Base directory for images
        images_per_class: Number of images per class
        
    Returns:
        List of file paths
    """
    alphabet = get_label_mapping()
    file_list = []
    
    for letter in alphabet:
        for j in range(images_per_class):
            file_path = f"{image_dir}{letter}/{j}.jpg"
            file_list.append(file_path)
    
    logger.info(f"Generated {len(file_list)} file paths for {len(alphabet)} classes")
    return file_list


def process_images(
    image_files: List[str],
    csv_path: str = 'keypoint.csv',
    max_num_hands: int = 2,
    min_detection_confidence: float = 0.5
):
    """
    Process images and extract landmarks.
    
    Args:
        image_files: List of image file paths
        csv_path: Output CSV file path
        max_num_hands: Maximum number of hands to detect
        min_detection_confidence: Minimum detection confidence threshold
    """
    logger.info(f"Starting image processing: {len(image_files)} files")
    logger.info(f"Output CSV: {csv_path}")
    
    # Download hand landmarker model if not exists
    model_path = Path("hand_landmarker.task")
    if not model_path.exists():
        logger.info("Downloading hand landmarker model...")
        url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
        urllib.request.urlretrieve(url, str(model_path))
        logger.info("Model downloaded.")
    
    # Create HandLandmarker
    options = HandLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=str(model_path)),
        running_mode=VisionRunningMode.IMAGE,
        num_hands=max_num_hands,
        min_hand_detection_confidence=min_detection_confidence
    )
    hand_landmarker = HandLandmarker.create_from_options(options)
    
    # Process images
    processed_count = 0
    skipped_count = 0
    error_count = 0
    
    for idx, file in enumerate(image_files):
        # Check if file exists
        if not Path(file).exists():
            skipped_count += 1
            continue
        
        # Read image
        try:
            image = cv2.imread(file)
            if image is None:
                logger.warning(f"Could not read image: {file}")
                error_count += 1
                continue
            
            # Flip horizontally for consistent handedness
            image = cv2.flip(image, 1)
            
            # Convert BGR to RGB for MediaPipe
            rgb_image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            
            # Create MediaPipe Image
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_image)
            
            # Process with MediaPipe
            results = hand_landmarker.detect(mp_image)
            
            # Skip if no hand detected
            if not results.hand_landmarks:
                skipped_count += 1
                continue
            
            # Process each detected hand
            for hand_landmarks in results.hand_landmarks:
                # Convert normalized landmarks to pixel coordinates
                h, w, _ = image.shape
                landmark_list = []
                for lm in hand_landmarks:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    landmark_list.append([x, y])
                
                # Preprocess landmarks
                pre_processed_landmark_list = pre_process_landmark(landmark_list)
                
                # Extract label from file path
                # File path format: images/data/<LETTER>/<N>.jpg
                label = Path(file).parent.name
                
                # Write to CSV
                logging_csv(label, pre_processed_landmark_list, csv_path)
                processed_count += 1
            
            # Progress indicator
            if (idx + 1) % 100 == 0:
                logger.info(f"Progress: {idx + 1}/{len(image_files)} files processed")
                
        except Exception as e:
            logger.error(f"Error processing {file}: {e}")
            error_count += 1
            continue
    
    hand_landmarker.close()
    
    # Summary
    logger.info("=" * 60)
    logger.info("Processing complete:")
    logger.info(f"  Processed: {processed_count} samples")
    logger.info(f"  Skipped: {skipped_count} (no hand detected or file not found)")
    logger.info(f"  Errors: {error_count}")
    logger.info("=" * 60)


def main():
    """Main entry point."""
    logger.info("ISL Dataset Keypoint Generation")
    logger.info("=" * 60)
    
    # Configuration
    image_dir = 'images/data/'
    csv_path = 'keypoint.csv'
    images_per_class = 1200
    
    # Check existing progress
    csv_path_obj = Path(csv_path)
    skip_count = 0
    if csv_path_obj.exists():
        with open(csv_path, 'r') as f:
            skip_count = sum(1 for _ in f)
        logger.info(f"Resuming: skipping first {skip_count} samples")
    
    # Generate file list
    image_files = generate_file_list(image_dir, images_per_class)
    
    # Skip already processed files
    if skip_count > 0:
        image_files = image_files[skip_count:]
        logger.info(f"Remaining: {len(image_files)} files to process")
    
    # Process images (append mode)
    process_images(image_files, csv_path)
    
    logger.info("Done!")


if __name__ == "__main__":
    main()
