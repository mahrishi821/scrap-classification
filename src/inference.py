"""
Lightweight Inference Script using ONNX Runtime
Capable of taking 1 image/frame and outputting predicted class & confidence
"""

import os
import json
import time
from pathlib import Path
import numpy as np
from PIL import Image
import onnxruntime as ort


class ONNXInference:
    """Lightweight ONNX inference class"""

    def __init__(self, onnx_model_path, model_info_path):
        """
        Initialize ONNX inference

        Args:
            onnx_model_path: Path to ONNX model file
            model_info_path: Path to model info JSON file
        """

        print("\n" + "=" * 60)
        print("INITIALIZING ONNX INFERENCE")
        print("=" * 60)

        # Load model info
        with open(model_info_path, 'r') as f:
            self.model_info = json.load(f)

        self.classes = self.model_info['classes']
        self.input_size = self.model_info['input_size']
        self.mean = np.array(self.model_info['normalization']['mean']).reshape(1, 3, 1, 1)
        self.std = np.array(self.model_info['normalization']['std']).reshape(1, 3, 1, 1)

        print(f"\n📂 Loading ONNX model from: {onnx_model_path}")
        print(f"   Classes: {self.classes}")
        print(f"   Input size: {self.input_size}x{self.input_size}")

        # Create ONNX Runtime session
        self.session = ort.InferenceSession(
            onnx_model_path,
            providers=['CUDAExecutionProvider', 'CPUExecutionProvider']
        )

        # Get input/output names
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

        print(f"✅ Model loaded successfully!")
        print(f"   Provider: {self.session.get_providers()[0]}")

    def preprocess_image(self, image_path):
        """
        Preprocess image for inference

        Args:
            image_path: Path to image file

        Returns:
            Preprocessed numpy array
        """

        # Load and resize image
        img = Image.open(image_path).convert('RGB')
        img = img.resize((self.input_size, self.input_size))

        # Convert to numpy array and normalize
        img_array = np.array(img).astype(np.float32) / 255.0

        # Transpose to CHW format and add batch dimension
        img_array = img_array.transpose(2, 0, 1)  # HWC to CHW
        img_array = np.expand_dims(img_array, axis=0)  # Add batch dimension

        # Normalize using ImageNet stats
        img_array = (img_array - self.mean) / self.std

        return img_array.astype(np.float32)

    def predict(self, image_path, return_all_probs=False):
        """
        Run inference on a single image

        Args:
            image_path: Path to image file
            return_all_probs: If True, return probabilities for all classes

        Returns:
            Dictionary with prediction results
        """

        # Preprocess image
        input_data = self.preprocess_image(image_path)

        # Measure inference time
        start_time = time.time()

        # Run inference
        outputs = self.session.run([self.output_name], {self.input_name: input_data})
        logits = outputs[0][0]  # Remove batch dimension

        inference_time = (time.time() - start_time) * 1000  # Convert to ms

        # Apply softmax to get probabilities
        exp_logits = np.exp(logits - np.max(logits))  # Subtract max for numerical stability
        probabilities = exp_logits / np.sum(exp_logits)

        # Get predicted class and confidence
        predicted_idx = np.argmax(probabilities)
        confidence = probabilities[predicted_idx]
        predicted_class = self.classes[predicted_idx]

        result = {
            'predicted_class': predicted_class,
            'confidence': float(confidence),
            'inference_time_ms': float(inference_time),
            'image_path': str(image_path)
        }

        if return_all_probs:
            result['all_probabilities'] = {
                self.classes[i]: float(probabilities[i])
                for i in range(len(self.classes))
            }

        return result

    def predict_batch(self, image_paths):
        """
        Run inference on multiple images

        Args:
            image_paths: List of image paths

        Returns:
            List of prediction results
        """

        results = []
        for img_path in image_paths:
            result = self.predict(img_path)
            results.append(result)

        return results


def print_prediction(result, show_all_probs=False):
    """Pretty print prediction results"""

    print("\n" + "-" * 60)
    print(f"📸 Image: {Path(result['image_path']).name}")
    print(f"🎯 Predicted Class: {result['predicted_class'].upper()}")
    print(f"📊 Confidence: {result['confidence'] * 100:.2f}%")
    print(f"⏱️  Inference Time: {result['inference_time_ms']:.2f} ms")

    # Confidence flag
    if result['confidence'] < 0.7:
        print(f"⚠️  LOW CONFIDENCE WARNING (< 70%)")

    if show_all_probs and 'all_probabilities' in result:
        print(f"\n📊 All Class Probabilities:")
        sorted_probs = sorted(
            result['all_probabilities'].items(),
            key=lambda x: x[1],
            reverse=True
        )
        for class_name, prob in sorted_probs:
            bar = "█" * int(prob * 30)
            print(f"   {class_name:12s}: {prob * 100:5.2f}% {bar}")

    print("-" * 60)


def test_inference_on_samples(inference_engine, data_dir, num_samples=5):
    """
    Test inference on sample images from dataset

    Args:
        inference_engine: ONNXInference instance
        data_dir: Path to dataset directory
        num_samples: Number of samples per class to test
    """

    print("\n" + "=" * 60)
    print("TESTING INFERENCE ON SAMPLE IMAGES")
    print("=" * 60)

    data_dir = Path(data_dir)

    # Get sample images from each class
    all_results = []

    for class_name in inference_engine.classes:
        class_dir = data_dir / class_name
        if not class_dir.exists():
            print(f"⚠️  Warning: Class directory not found: {class_dir}")
            continue

        # Get sample images
        images = list(class_dir.glob('*.jpg'))[:num_samples]

        print(f"\n📦 Testing class: {class_name.upper()}")

        for img_path in images:
            result = inference_engine.predict(img_path, return_all_probs=True)
            all_results.append(result)
            print_prediction(result, show_all_probs=False)

    # Calculate average inference time
    avg_inference_time = np.mean([r['inference_time_ms'] for r in all_results])
    print(f"\n⏱️  Average Inference Time: {avg_inference_time:.2f} ms")
    print(f"🚀 Throughput: {1000 / avg_inference_time:.1f} FPS")

    return all_results


def single_image_inference(image_path, onnx_model_path='models/best_model.onnx',
                           model_info_path='models/model_info.json'):
    """
    Run inference on a single image (main use case)

    Args:
        image_path: Path to image
        onnx_model_path: Path to ONNX model
        model_info_path: Path to model info
    """

    # Initialize inference engine
    inference_engine = ONNXInference(onnx_model_path, model_info_path)

    # Run inference
    result = inference_engine.predict(image_path, return_all_probs=True)

    # Print results
    print_prediction(result, show_all_probs=True)

    return result


def main():
    """Main inference demo"""

    print("\n" + "=" * 60)
    print("ONNX INFERENCE DEMONSTRATION")
    print("=" * 60)

    # Paths
    ONNX_MODEL_PATH = 'models/best_model.onnx'
    MODEL_INFO_PATH = 'models/model_info.json'
    DATA_DIR = 'data/dataset'

    # Check if files exist
    if not Path(ONNX_MODEL_PATH).exists():
        print(f"❌ Error: ONNX model not found at {ONNX_MODEL_PATH}")
        print("   Please convert the model first: python src/convert_to_onnx.py")
        return

    if not Path(MODEL_INFO_PATH).exists():
        print(f"❌ Error: Model info not found at {MODEL_INFO_PATH}")
        print("   Please convert the model first: python src/convert_to_onnx.py")
        return

    # Initialize inference engine
    inference_engine = ONNXInference(ONNX_MODEL_PATH, MODEL_INFO_PATH)

    # Test on sample images
    test_inference_on_samples(inference_engine, DATA_DIR, num_samples=3)

    print("\n" + "=" * 60)
    print("✅ INFERENCE TESTING COMPLETE!")
    print("=" * 60)
    print("\n🎯 Usage Example:")
    print("   from inference import single_image_inference")
    print("   result = single_image_inference('path/to/image.jpg')")


if __name__ == '__main__':
    main()