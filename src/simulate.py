"""
Real-Time Conveyor Belt Simulation for Material Classification
Simulates frames being captured at intervals and classifies them in real-time
"""

import os
import time
import csv
from pathlib import Path
from datetime import datetime
import random
import json
import numpy as np
from tqdm import tqdm

from inference import ONNXInference


class ConveyorSimulator:
    """Simulates a conveyor belt system for material sorting"""

    def __init__(self, onnx_model_path, model_info_path, confidence_threshold=0.7):
        """
        Initialize conveyor simulator

        Args:
            onnx_model_path: Path to ONNX model
            model_info_path: Path to model info JSON
            confidence_threshold: Threshold for low confidence warnings
        """

        print("\n" + "=" * 60)
        print("INITIALIZING CONVEYOR BELT SIMULATOR")
        print("=" * 60)

        # Initialize inference engine
        self.inference_engine = ONNXInference(onnx_model_path, model_info_path)
        self.confidence_threshold = confidence_threshold

        # Statistics
        self.total_processed = 0
        self.low_confidence_count = 0
        self.class_counts = {cls: 0 for cls in self.inference_engine.classes}

        print(f"\n⚙️  Configuration:")
        print(f"   Confidence Threshold: {confidence_threshold * 100:.0f}%")
        print(f"   Classes: {self.inference_engine.classes}")

    def simulate_frame_capture(self, image_folder, interval=1.0, max_frames=None,
                               shuffle=True):
        """
        Simulate conveyor belt capturing frames at intervals

        Args:
            image_folder: Folder containing images to simulate
            interval: Time interval between frames (seconds)
            max_frames: Maximum number of frames to process (None = all)
            shuffle: Whether to shuffle images
        """

        print("\n" + "=" * 60)
        print("STARTING CONVEYOR BELT SIMULATION")
        print("=" * 60)

        # Get all images
        image_folder = Path(image_folder)
        image_paths = []

        # Collect images from all class folders
        for class_folder in image_folder.iterdir():
            if class_folder.is_dir():
                images = list(class_folder.glob('*.jpg')) + list(class_folder.glob('*.png'))
                image_paths.extend(images)

        if shuffle:
            random.shuffle(image_paths)

        if max_frames:
            image_paths = image_paths[:max_frames]

        print(f"\n📊 Simulation Parameters:")
        print(f"   Total frames to process: {len(image_paths)}")
        print(f"   Frame interval: {interval} seconds")
        print(f"   Estimated duration: {len(image_paths) * interval:.1f} seconds")

        # Create results directory
        results_dir = Path('D:/Projects/scrap-classification/results')
        results_dir.mkdir(exist_ok=True)

        # Create CSV file for logging
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        csv_path = results_dir / f'conveyor_results_{timestamp}.csv'

        # Initialize CSV
        with open(csv_path, 'w', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                'Frame_ID', 'Timestamp', 'Image_Path', 'True_Class',
                'Predicted_Class', 'Confidence', 'Inference_Time_ms',
                'Low_Confidence_Flag'
            ])

        print(f"\n📝 Results will be logged to: {csv_path}")
        print("\n" + "=" * 60)
        print("🎬 SIMULATION RUNNING...")
        print("=" * 60 + "\n")

        # Run simulation
        start_time = time.time()

        for frame_id, img_path in enumerate(tqdm(image_paths, desc="Processing frames"), 1):
            # Simulate frame capture delay
            if interval > 0:
                time.sleep(interval)

            # Get true class from folder name
            true_class = img_path.parent.name

            # Run inference
            result = self.inference_engine.predict(img_path)

            # Update statistics
            self.total_processed += 1
            self.class_counts[result['predicted_class']] += 1

            # Check confidence
            low_confidence_flag = result['confidence'] < self.confidence_threshold
            if low_confidence_flag:
                self.low_confidence_count += 1

            # Log to console
            self._log_to_console(frame_id, result, true_class, low_confidence_flag)

            # Log to CSV
            self._log_to_csv(csv_path, frame_id, result, true_class, low_confidence_flag)

        total_time = time.time() - start_time

        # Print summary
        self._print_summary(total_time, csv_path)

        return csv_path

    def _log_to_console(self, frame_id, result, true_class, low_confidence_flag):
        """Log classification result to console"""

        # Color coding for matches
        match_symbol = "✅" if result['predicted_class'] == true_class else "❌"
        confidence_symbol = "⚠️ " if low_confidence_flag else "✓"

        print(f"Frame {frame_id:4d} | "
              f"True: {true_class:8s} | "
              f"Pred: {result['predicted_class']:8s} {match_symbol} | "
              f"Conf: {result['confidence'] * 100:5.1f}% {confidence_symbol} | "
              f"Time: {result['inference_time_ms']:5.1f}ms")

        if low_confidence_flag:
            print(f"           └─> ⚠️  LOW CONFIDENCE DETECTED! Manual review recommended.")

    def _log_to_csv(self, csv_path, frame_id, result, true_class, low_confidence_flag):
        """Log classification result to CSV"""

        timestamp = datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:-3]

        with open(csv_path, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow([
                frame_id,
                timestamp,
                result['image_path'],
                true_class,
                result['predicted_class'],
                f"{result['confidence']:.4f}",
                f"{result['inference_time_ms']:.2f}",
                'YES' if low_confidence_flag else 'NO'
            ])

    def _print_summary(self, total_time, csv_path):
        """Print simulation summary"""

        print("\n" + "=" * 60)
        print("SIMULATION COMPLETE - SUMMARY")
        print("=" * 60)

        print(f"\n📊 Performance Metrics:")
        print(f"   Total frames processed: {self.total_processed}")
        print(f"   Total time: {total_time:.2f} seconds")
        print(f"   Average time per frame: {total_time / self.total_processed:.2f} seconds")
        print(f"   Throughput: {self.total_processed / total_time:.2f} FPS")

        print(f"\n🎯 Classification Statistics:")
        print(f"   Low confidence detections: {self.low_confidence_count} "
              f"({self.low_confidence_count / self.total_processed * 100:.1f}%)")

        print(f"\n📦 Predicted Class Distribution:")
        for class_name, count in sorted(self.class_counts.items(),
                                        key=lambda x: x[1], reverse=True):
            percentage = count / self.total_processed * 100
            bar = "█" * int(percentage / 2)
            print(f"   {class_name:12s}: {count:4d} ({percentage:5.1f}%) {bar}")

        print(f"\n📝 Results saved to: {csv_path}")
        print("=" * 60)


def simulate_active_learning(csv_path, confidence_threshold=0.7):
    """
    Simulate active learning by identifying misclassifications
    and preparing them for retraining queue

    Args:
        csv_path: Path to simulation results CSV
        confidence_threshold: Threshold for flagging low confidence
    """

    print("\n" + "=" * 60)
    print("ACTIVE LEARNING SIMULATION")
    print("=" * 60)

    # Read results
    import pandas as pd
    df = pd.read_csv(csv_path)

    # Identify misclassifications
    df['Is_Correct'] = df['True_Class'] == df['Predicted_Class']
    misclassifications = df[~df['Is_Correct']]

    # Identify low confidence predictions
    low_confidence = df[df['Confidence'].astype(float) < confidence_threshold]

    # Combine for retraining queue
    retraining_candidates = pd.concat([misclassifications, low_confidence]).drop_duplicates()

    print(f"\n📊 Active Learning Analysis:")
    print(f"   Total predictions: {len(df)}")
    print(f"   Misclassifications: {len(misclassifications)} "
          f"({len(misclassifications) / len(df) * 100:.1f}%)")
    print(f"   Low confidence: {len(low_confidence)} "
          f"({len(low_confidence) / len(df) * 100:.1f}%)")
    print(f"   Retraining queue size: {len(retraining_candidates)}")

    # Save retraining queue
    retraining_path = Path(csv_path).parent / f'retraining_queue_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    retraining_candidates.to_csv(retraining_path, index=False)

    print(f"\n✅ Retraining queue saved to: {retraining_path}")

    # Confusion analysis
    if len(misclassifications) > 0:
        print(f"\n🔍 Common Misclassification Patterns:")
        confusion_pairs = misclassifications.groupby(['True_Class', 'Predicted_Class']).size().sort_values(
            ascending=False)
        for (true_cls, pred_cls), count in confusion_pairs.head(5).items():
            print(f"   {true_cls:10s} → {pred_cls:10s}: {count} times")

    return retraining_path


def manual_override_demo(csv_path):
    """
    Simulate manual override logic for flagged predictions

    Args:
        csv_path: Path to simulation results CSV
    """

    print("\n" + "=" * 60)
    print("MANUAL OVERRIDE SIMULATION")
    print("=" * 60)

    import pandas as pd
    df = pd.read_csv(csv_path)

    # Flag predictions for manual review
    df['Manual_Review_Required'] = df['Low_Confidence_Flag'] == 'YES'

    # Simulate manual corrections
    manual_review_count = df['Manual_Review_Required'].sum()

    print(f"\n📋 Manual Review Queue:")
    print(f"   Items requiring review: {manual_review_count}")
    print(f"   Review rate: {manual_review_count / len(df) * 100:.1f}% of total")

    # Save manual review queue
    review_queue = df[df['Manual_Review_Required']]
    review_path = Path(csv_path).parent / f'manual_review_queue_{datetime.now().strftime("%Y%m%d_%H%M%S")}.csv'
    review_queue.to_csv(review_path, index=False)

    print(f"✅ Manual review queue saved to: {review_path}")

    return review_path


def main():
    """Main simulation pipeline"""

    print("\n" + "=" * 60)
    print("REAL-TIME CONVEYOR BELT SIMULATION")
    print("=" * 60)

    # Configuration
    ONNX_MODEL_PATH = 'models/best_model.onnx'
    MODEL_INFO_PATH = 'models/model_info.json'
    DATA_DIR = 'data/dataset'
    FRAME_INTERVAL = 0.5  # seconds between frames
    MAX_FRAMES = 50  # Number of frames to simulate (set to None for all)
    CONFIDENCE_THRESHOLD = 0.7

    # Check if files exist
    if not Path(ONNX_MODEL_PATH).exists():
        print(f"❌ Error: ONNX model not found at {ONNX_MODEL_PATH}")
        print("   Please convert the model first: python src/convert_to_onnx.py")
        return

    # Initialize simulator
    simulator = ConveyorSimulator(
        ONNX_MODEL_PATH,
        MODEL_INFO_PATH,
        confidence_threshold=CONFIDENCE_THRESHOLD
    )

    # Run simulation
    csv_path = simulator.simulate_frame_capture(
        DATA_DIR,
        interval=FRAME_INTERVAL,
        max_frames=MAX_FRAMES,
        shuffle=True
    )

    # Bonus: Active Learning Simulation
    print("\n" + "=" * 60)
    print("BONUS FEATURES")
    print("=" * 60)

    retraining_path = simulate_active_learning(csv_path, CONFIDENCE_THRESHOLD)
    review_path = manual_override_demo(csv_path)

    print("\n" + "=" * 60)
    print("✅ ALL SIMULATIONS COMPLETE!")
    print("=" * 60)
    print(f"\n📦 Generated Files:")
    print(f"   1. Simulation results: {csv_path}")
    print(f"   2. Retraining queue: {retraining_path}")
    print(f"   3. Manual review queue: {review_path}")



if __name__ == '__main__':
    main()