"""
Performance Benchmarking Script

This script measures the performance of the ISL detection pipeline,
including MediaPipe processing time, model inference time, and overall FPS.

Usage:
    python benchmarks/performance.py
    python benchmarks/performance.py --model model.h5 --frames 100

Requirements:
    - OpenCV
    - MediaPipe
    - TensorFlow/Keras
    - NumPy
"""

import sys
import time
import logging
import argparse
from pathlib import Path
from typing import Dict, Any, List

import cv2
import numpy as np

# Add project root to path for imports
sys.path.insert(0, str(Path(__file__).parent.parent))
from utils.landmark_utils import calc_landmark_list, pre_process_landmark

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def benchmark_detection(
    model_path: str = "model.h5",
    num_frames: int = 100,
    warmup_frames: int = 10,
    input_size: tuple = (640, 480)
) -> Dict[str, Any]:
    """
    Benchmark the detection pipeline.
    
    Args:
        model_path: Path to trained model
        num_frames: Number of frames to benchmark
        warmup_frames: Number of warmup frames (not counted)
        input_size: Input frame size (width, height)
        
    Returns:
        Dictionary of benchmark results
    """
    import mediapipe as mp
    
    logger.info(f"Starting benchmark with {num_frames} frames")
    logger.info(f"Input size: {input_size}")
    
    # Load model
    try:
        from tensorflow import keras
        model = keras.models.load_model(model_path)
        logger.info("Model loaded successfully")
    except ImportError:
        logger.error("TensorFlow is required for benchmarking")
        raise
    except Exception as e:
        logger.error(f"Failed to load model: {e}")
        raise
    
    # Initialize MediaPipe
    mp_hands = mp.solutions.hands
    hands = mp_hands.Hands(
        model_complexity=0,
        max_num_hands=2,
        min_detection_confidence=0.5,
        min_tracking_confidence=0.5
    )
    
    # Label mapping
    import string
    alphabet = ['1','2','3','4','5','6','7','8','9'] + list(string.ascii_uppercase)
    
    # Create synthetic input frame
    synthetic_frame = np.random.randint(0, 255, (input_size[1], input_size[0], 3), dtype=np.uint8)
    
    # Warmup
    logger.info(f"Warming up with {warmup_frames} frames...")
    for _ in range(warmup_frames):
        _process_frame(hands, model, synthetic_frame, alphabet)
    
    # Benchmark
    logger.info(f"Benchmarking {num_frames} frames...")
    
    frame_times = []
    mediapipe_times = []
    inference_times = []
    preprocessing_times = []
    
    for i in range(num_frames):
        start_time = time.perf_counter()
        
        # Process frame
        frame_start = time.perf_counter()
        rgb_frame = cv2.cvtColor(synthetic_frame, cv2.COLOR_BGR2RGB)
        
        # MediaPipe processing
        mp_start = time.perf_counter()
        results = hands.process(rgb_frame)
        mp_end = time.perf_counter()
        mediapipe_times.append(mp_end - mp_start)
        
        # Landmark extraction and preprocessing
        preprocess_start = time.perf_counter()
        if results.multi_hand_landmarks:
            for hand_landmarks in results.multi_hand_landmarks:
                landmark_list = calc_landmark_list(synthetic_frame, hand_landmarks)
                processed = pre_process_landmark(landmark_list)
                input_data = np.array([processed], dtype=np.float32)
                
                # Model inference
                inference_start = time.perf_counter()
                predictions = model.predict(input_data, verbose=0)
                inference_end = time.perf_counter()
                inference_times.append(inference_end - inference_start)
                
                class_idx = np.argmax(predictions[0])
                label = alphabet[class_idx]
        
        preprocess_end = time.perf_counter()
        preprocessing_times.append(preprocess_end - preprocess_start)
        
        end_time = time.perf_counter()
        frame_times.append(end_time - start_time)
        
        # Progress indicator
        if (i + 1) % 20 == 0:
            logger.info(f"Progress: {i + 1}/{num_frames}")
    
    # Calculate statistics
    results = {
        "num_frames": num_frames,
        "warmup_frames": warmup_frames,
        "input_size": input_size,
        "total_time": sum(frame_times),
        "avg_frame_time": np.mean(frame_times),
        "std_frame_time": np.std(frame_times),
        "min_frame_time": np.min(frame_times),
        "max_frame_time": np.max(frame_times),
        "fps": 1.0 / np.mean(frame_times) if np.mean(frame_times) > 0 else 0,
        "avg_mediapipe_time": np.mean(mediapipe_times),
        "avg_inference_time": np.mean(inference_times) if inference_times else 0,
        "avg_preprocessing_time": np.mean(preprocessing_times),
        "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")
    }
    
    # Log results
    logger.info("\n" + "=" * 60)
    logger.info("Benchmark Results:")
    logger.info("=" * 60)
    logger.info(f"Total frames: {results['num_frames']}")
    logger.info(f"Total time: {results['total_time']:.2f} seconds")
    logger.info(f"Average frame time: {results['avg_frame_time']*1000:.2f} ms")
    logger.info(f"Frame time std: {results['std_frame_time']*1000:.2f} ms")
    logger.info(f"Min frame time: {results['min_frame_time']*1000:.2f} ms")
    logger.info(f"Max frame time: {results['max_frame_time']*1000:.2f} ms")
    logger.info(f"FPS: {results['fps']:.2f}")
    logger.info(f"Average MediaPipe time: {results['avg_mediapipe_time']*1000:.2f} ms")
    logger.info(f"Average inference time: {results['avg_inference_time']*1000:.2f} ms")
    logger.info(f"Average preprocessing time: {results['avg_preprocessing_time']*1000:.2f} ms")
    logger.info("=" * 60)
    
    # Cleanup
    hands.close()
    
    return results


def _process_frame(hands, model, frame, alphabet):
    """Process a single frame (helper for warmup)."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    results = hands.process(rgb_frame)
    
    if results.multi_hand_landmarks:
        for hand_landmarks in results.multi_hand_landmarks:
            landmark_list = calc_landmark_list(frame, hand_landmarks)
            processed = pre_process_landmark(landmark_list)
            input_data = np.array([processed], dtype=np.float32)
            predictions = model.predict(input_data, verbose=0)
            class_idx = np.argmax(predictions[0])


def main():
    """Main benchmark entry point."""
    parser = argparse.ArgumentParser(description='Benchmark ISL detection performance')
    parser.add_argument('--model', type=str, default='model.h5',
                        help='Path to trained model file')
    parser.add_argument('--frames', type=int, default=100,
                        help='Number of frames to benchmark')
    parser.add_argument('--warmup', type=int, default=10,
                        help='Number of warmup frames')
    parser.add_argument('--width', type=int, default=640,
                        help='Input frame width')
    parser.add_argument('--height', type=int, default=480,
                        help='Input frame height')
    
    args = parser.parse_args()
    
    # Run benchmark
    results = benchmark_detection(
        model_path=args.model,
        num_frames=args.frames,
        warmup_frames=args.warmup,
        input_size=(args.width, args.height)
    )
    
    # Save results
    import json
    output_path = Path("reports/benchmark_results.json")
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(output_path, "w") as f:
        json.dump(results, f, indent=2)
    
    logger.info(f"Results saved to: {output_path}")


if __name__ == "__main__":
    main()
