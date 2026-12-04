"""
ISL Detection - Real-time Gesture Recognition

This script provides real-time Indian Sign Language (ISL) gesture recognition
using webcam input. It uses MediaPipe HandLandmarker for landmark detection
and a pre-trained neural network for gesture classification.

Supported gestures: 35 classes (1-9, A-Z)

Usage:
    python isl_detection.py
    python isl_detection.py --camera 1
    python isl_detection.py --model model_trained.h5
    python isl_detection.py --confidence 0.65

Requirements:
    - OpenCV
    - MediaPipe
    - TensorFlow/Keras
    - NumPy
"""

import sys
import copy
import time
import logging
import argparse
import urllib.request
from pathlib import Path
from typing import Optional, Tuple, List

import cv2
import mediapipe as mp
import numpy as np

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent))
from utils.landmark_utils import (
    calc_landmark_list,
    pre_process_landmark,
    get_label_mapping,
    get_num_classes,
)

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

# Hand landmark connections for drawing
HAND_CONNECTIONS = [
    (0,1),(1,2),(2,3),(3,4),
    (0,5),(5,6),(6,7),(7,8),
    (0,9),(9,10),(10,11),(11,12),
    (0,13),(13,14),(14,15),(15,16),
    (0,17),(17,18),(18,19),(19,20),
    (5,9),(9,13),(13,17)
]

FINGER_TIPS = [4, 8, 12, 16, 20]


def draw_landmarks(frame, hand_landmarks_list, w, h):
    """Draw hand landmarks on frame."""
    for hand_landmarks in hand_landmarks_list:
        # Draw connections
        for start, end in HAND_CONNECTIONS:
            p1 = hand_landmarks[start]
            p2 = hand_landmarks[end]
            cv2.line(frame, (int(p1.x*w), int(p1.y*h)),
                     (int(p2.x*w), int(p2.y*h)), (0, 255, 0), 2)
        # Draw landmarks
        for j, point in enumerate(hand_landmarks):
            cx, cy = int(point.x * w), int(point.y * h)
            color = (0, 0, 255) if j in FINGER_TIPS else (255, 255, 255)
            cv2.circle(frame, (cx, cy), 5, color, -1)


class ISLDetector:
    """
    Indian Sign Language gesture detector.
    
    This class handles:
    - Model loading
    - MediaPipe hand detection
    - Landmark preprocessing
    - Gesture classification
    - Visualization
    """
    
    def __init__(
        self,
        model_path: str = "model.h5",
        confidence_threshold: float = 0.6,
        max_num_hands: int = 2,
        min_detection_confidence: float = 0.5,
    ):
        """
        Initialize the ISL detector.
        
        Args:
            model_path: Path to the trained Keras model
            confidence_threshold: Minimum confidence to display prediction
            max_num_hands: Maximum number of hands to detect
            min_detection_confidence: MediaPipe detection confidence
        """
        self.confidence_threshold = confidence_threshold
        self.class_labels = get_label_mapping()
        self.num_classes = get_num_classes()
        
        # Load model
        logger.info(f"Loading model from: {model_path}")
        try:
            from tensorflow import keras
            self.model = keras.models.load_model(model_path)
            logger.info(f"Model loaded successfully")
            logger.info(f"Input shape: {self.model.input_shape}")
            logger.info(f"Output shape: {self.model.output_shape}")
        except ImportError:
            logger.error("TensorFlow is not installed. Install with: pip install tensorflow")
            raise
        except Exception as e:
            logger.error(f"Failed to load model: {e}")
            raise
        
        # Download hand landmarker model if not exists
        model_file = Path("hand_landmarker.task")
        if not model_file.exists():
            logger.info("Downloading hand landmarker model...")
            url = "https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/latest/hand_landmarker.task"
            urllib.request.urlretrieve(url, str(model_file))
            logger.info("Model downloaded.")
        
        # Initialize MediaPipe HandLandmarker
        options = HandLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_file)),
            running_mode=VisionRunningMode.VIDEO,
            num_hands=max_num_hands,
            min_hand_detection_confidence=min_detection_confidence
        )
        self.hand_landmarker = HandLandmarker.create_from_options(options)
        
        # Prediction history for smoothing
        self.prediction_history = []
        self.smoothing_window = 5
    
    def detect(self, frame: np.ndarray, timestamp_ms: int) -> Tuple[np.ndarray, List[Tuple[str, float]]]:
        """
        Detect ISL gestures in a video frame.
        
        Args:
            frame: Input video frame (BGR format)
            timestamp_ms: Frame timestamp in milliseconds
            
        Returns:
            Tuple of (annotated_frame, list_of_detections)
            Each detection is (label, confidence)
        """
        # Flip frame for selfie view
        display_frame = cv2.flip(frame, 1)
        
        # Convert BGR to RGB for MediaPipe
        rgb_frame = cv2.cvtColor(display_frame, cv2.COLOR_BGR2RGB)
        
        # Create MediaPipe Image
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb_frame)
        
        # Process with MediaPipe
        results = self.hand_landmarker.detect_for_video(mp_image, timestamp_ms)
        
        detections = []
        h, w, _ = display_frame.shape
        
        if results.hand_landmarks:
            for hand_landmarks in results.hand_landmarks:
                # Convert normalized landmarks to pixel coordinates for preprocessing
                landmark_list = []
                for lm in hand_landmarks:
                    x = int(lm.x * w)
                    y = int(lm.y * h)
                    landmark_list.append([x, y])
                
                # Preprocess landmarks
                processed_landmarks = pre_process_landmark(landmark_list)
                
                # Convert to model input format
                input_data = np.array([processed_landmarks], dtype=np.float32)
                
                # Get model prediction
                try:
                    predictions = self.model.predict(input_data, verbose=0)
                    class_idx = np.argmax(predictions[0])
                    confidence = float(predictions[0][class_idx])
                    label = self.class_labels[class_idx]
                    
                    # Apply confidence threshold
                    if confidence >= self.confidence_threshold:
                        detections.append((label, confidence))
                    else:
                        detections.append(("Low confidence", confidence))
                    
                except Exception as e:
                    logger.error(f"Prediction error: {e}")
                    continue
            
            # Draw landmarks
            draw_landmarks(display_frame, results.hand_landmarks, w, h)
        
        return display_frame, detections
    
    def smooth_predictions(self, detections: List[Tuple[str, float]]) -> List[Tuple[str, float]]:
        """
        Apply temporal smoothing to reduce prediction jitter.
        
        Args:
            detections: List of (label, confidence) tuples
            
        Returns:
            Smoothed detections
        """
        if not detections:
            self.prediction_history.clear()
            return []
        
        # Add to history
        self.prediction_history.append(detections[0][0])
        
        # Keep only recent predictions
        if len(self.prediction_history) > self.smoothing_window:
            self.prediction_history.pop(0)
        
        # Return most common prediction if enough history
        if len(self.prediction_history) >= 3:
            from collections import Counter
            counts = Counter(self.prediction_history)
            most_common = counts.most_common(1)[0][0]
            return [(most_common, detections[0][1])]
        
        return detections


def open_camera(index: int, width: int, height: int):
    """
    Open a camera using every plausible Windows backend and resolution.

    Many laptop cameras only expose frames through DirectShow, and some
    reject an unsupported width/height by opening but delivering no frames.
    Returns (capture, backend_name) or (None, None).
    """
    backends = [
        ("MSMF", cv2.CAP_MSMF),
        ("DirectShow", cv2.CAP_DSHOW),
        ("Default", cv2.CAP_ANY),
    ]
    modes = [(width, height), (None, None)]  # requested resolution, then native

    for backend_name, backend in backends:
        for req_w, req_h in modes:
            cap = cv2.VideoCapture(index, backend)
            if not cap.isOpened():
                cap.release()
                continue

            if req_w and req_h:
                cap.set(cv2.CAP_PROP_FRAME_WIDTH, req_w)
                cap.set(cv2.CAP_PROP_FRAME_HEIGHT, req_h)

            good = 0
            for _ in range(8):
                ok, frame = cap.read()
                if ok and frame is not None and frame.size:
                    good += 1
                    if good >= 3:
                        break
                time.sleep(0.05)

            if good >= 3:
                mode = f"{req_w}x{req_h}" if req_w else "native"
                logger.info(f"Camera {index} opened via {backend_name} ({mode})")
                return cap, backend_name

            cap.release()

    return None, None


def parse_args():
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description='Indian Sign Language Gesture Detection'
    )
    parser.add_argument(
        '--model', '-m',
        type=str,
        default='model.h5',
        help='Path to trained model file (default: model.h5)'
    )
    parser.add_argument(
        '--camera', '-c',
        type=int,
        default=0,
        help='Camera index (default: 0)'
    )
    parser.add_argument(
        '--confidence',
        type=float,
        default=0.6,
        help='Detection confidence threshold (default: 0.6)'
    )
    parser.add_argument(
        '--width',
        type=int,
        default=1280,
        help='Camera frame width (default: 1280)'
    )
    parser.add_argument(
        '--height',
        type=int,
        default=720,
        help='Camera frame height (default: 720)'
    )
    parser.add_argument(
        '--no-flip',
        action='store_true',
        help='Disable horizontal flip (selfie view)'
    )
    parser.add_argument(
        '--verbose', '-v',
        action='store_true',
        help='Enable verbose logging'
    )
    
    return parser.parse_args()


def main():
    """Main detection loop."""
    args = parse_args()
    
    # Set log level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    logger.info("ISL Detection Starting...")
    logger.info(f"Model: {args.model}")
    logger.info(f"Camera: {args.camera}")
    logger.info(f"Confidence threshold: {args.confidence}")
    
    # Initialize detector
    try:
        detector = ISLDetector(
            model_path=args.model,
            confidence_threshold=args.confidence
        )
    except Exception as e:
        logger.error(f"Failed to initialize detector: {e}")
        return
    
    # Open camera (tries MSMF, DirectShow and native resolution fallbacks)
    cap, backend = open_camera(args.camera, args.width, args.height)
    if cap is None:
        logger.error(
            f"Could not get frames from camera {args.camera}. "
            "Close Zoom/Teams/Camera app, check the camera hotkey (Fn+F9), "
            "then try again with --camera 1 or reboot."
        )
        return

    logger.info(f"Camera opened successfully via {backend}")
    logger.info("Press ESC to exit, R to reset prediction history")
    
    frame_count = 0
    consecutive_failures = 0
    
    try:
        while cap.isOpened():
            success, frame = cap.read()
            if not success:
                consecutive_failures += 1
                if consecutive_failures == 1 or consecutive_failures % 30 == 0:
                    logger.warning(
                        f"Empty frame received ({consecutive_failures} in a row)"
                    )
                if consecutive_failures >= 90:
                    logger.error(
                        "Camera stopped delivering frames. Exiting so the "
                        "problem is visible instead of hanging."
                    )
                    break
                time.sleep(0.02)
                continue
            consecutive_failures = 0
            
            # Calculate timestamp
            timestamp_ms = int(frame_count * 33.33)  # ~30fps
            frame_count += 1
            
            # Detect gestures
            display_frame, detections = detector.detect(frame, timestamp_ms)
            
            # Apply smoothing
            smoothed_detections = detector.smooth_predictions(detections)
            
            # Display results
            if smoothed_detections:
                label, confidence = smoothed_detections[0]
                cv2.putText(
                    display_frame,
                    f"{label} ({confidence:.2%})",
                    (50, 50),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.5,
                    (0, 255, 0) if confidence >= detector.confidence_threshold else (0, 0, 255),
                    2
                )
                logger.debug(f"Detected: {label} ({confidence:.2%})")
            
            # Show frame
            cv2.imshow('Indian Sign Language Detector', display_frame)
            
            # Handle keyboard input
            key = cv2.waitKey(5) & 0xFF
            if key == 27:  # ESC
                logger.info("ESC pressed, exiting...")
                break
            elif key == ord('r') or key == ord('R'):
                detector.prediction_history.clear()
                logger.info("Prediction history cleared")
    
    except KeyboardInterrupt:
        logger.info("Interrupted by user")
    except Exception as e:
        logger.error(f"Error during detection: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        detector.hand_landmarker.close()
        logger.info("Resources released")


if __name__ == "__main__":
    main()
