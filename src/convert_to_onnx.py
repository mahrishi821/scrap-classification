"""
Convert PyTorch model to ONNX format for deployment
"""

import torch
import torch.onnx
import onnx
import onnxruntime as ort
import numpy as np
import json
from pathlib import Path
from train import MaterialClassifier


def convert_to_onnx(model_path, onnx_path, img_size=224):
    """
    Convert PyTorch model to ONNX format

    Args:
        model_path: Path to saved PyTorch model
        onnx_path: Path to save ONNX model
        img_size: Input image size
    """

    print("\n" + "=" * 60)
    print("CONVERTING MODEL TO ONNX")
    print("=" * 60)

    # Load model
    print(f"\n📂 Loading PyTorch model from: {model_path}")
    checkpoint = torch.load(model_path, map_location='cpu')

    num_classes = checkpoint['num_classes']
    classes = checkpoint['classes']

    model = MaterialClassifier(num_classes=num_classes, pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    print(f"✅ Model loaded successfully")
    print(f"   Classes: {classes}")
    print(f"   Number of classes: {num_classes}")

    # Create dummy input
    dummy_input = torch.randn(1, 3, img_size, img_size)

    # Export to ONNX
    print(f"\n🔄 Converting to ONNX...")
    print(f"   Input shape: {dummy_input.shape}")

    torch.onnx.export(
        model,
        dummy_input,
        onnx_path,
        export_params=True,
        opset_version=12,
        do_constant_folding=True,
        input_names=['input'],
        output_names=['output'],
        dynamic_axes={
            'input': {0: 'batch_size'},
            'output': {0: 'batch_size'}
        }
    )

    print(f"✅ ONNX model saved to: {onnx_path}")

    # Verify ONNX model
    print(f"\n🔍 Verifying ONNX model...")
    onnx_model = onnx.load(onnx_path)
    onnx.checker.check_model(onnx_model)
    print("✅ ONNX model is valid!")

    # Get model size
    model_size_mb = Path(onnx_path).stat().st_size / (1024 * 1024)
    print(f"📊 Model size: {model_size_mb:.2f} MB")

    return onnx_path, classes


def test_onnx_inference(onnx_path, classes, img_size=224):
    """
    Test ONNX model inference

    Args:
        onnx_path: Path to ONNX model
        classes: List of class names
        img_size: Input image size
    """

    print("\n" + "=" * 60)
    print("TESTING ONNX INFERENCE")
    print("=" * 60)

    # Create ONNX Runtime session
    print(f"\n🔧 Creating ONNX Runtime session...")
    session = ort.InferenceSession(onnx_path)

    # Get input/output names
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    print(f"✅ Session created")
    print(f"   Input name: {input_name}")
    print(f"   Output name: {output_name}")

    # Test inference with dummy data
    print(f"\n🧪 Running test inference...")
    dummy_input = np.random.randn(1, 3, img_size, img_size).astype(np.float32)

    # Measure inference time
    import time
    start_time = time.time()

    outputs = session.run([output_name], {input_name: dummy_input})

    inference_time = (time.time() - start_time) * 1000  # Convert to ms

    # Get prediction
    predictions = outputs[0]
    predicted_class = np.argmax(predictions, axis=1)[0]
    confidence = np.max(predictions)

    print(f"✅ Inference successful!")
    print(f"   Inference time: {inference_time:.2f} ms")
    print(f"   Predicted class: {classes[predicted_class]}")
    print(f"   Confidence: {confidence:.4f}")

    return inference_time


def compare_pytorch_onnx(model_path, onnx_path, img_size=224):
    """
    Compare PyTorch and ONNX model outputs

    Args:
        model_path: Path to PyTorch model
        onnx_path: Path to ONNX model
        img_size: Input image size
    """

    print("\n" + "=" * 60)
    print("COMPARING PYTORCH vs ONNX")
    print("=" * 60)

    # Load PyTorch model
    checkpoint = torch.load(model_path, map_location='cpu')
    model = MaterialClassifier(num_classes=checkpoint['num_classes'], pretrained=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()

    # Load ONNX model
    session = ort.InferenceSession(onnx_path)
    input_name = session.get_inputs()[0].name
    output_name = session.get_outputs()[0].name

    # Create test input
    test_input = torch.randn(1, 3, img_size, img_size)

    # PyTorch inference
    with torch.no_grad():
        pytorch_output = model(test_input).numpy()

    # ONNX inference
    onnx_output = session.run([output_name], {input_name: test_input.numpy()})[0]

    # Compare outputs
    diff = np.abs(pytorch_output - onnx_output).max()

    print(f"\n📊 Output comparison:")
    print(f"   PyTorch output shape: {pytorch_output.shape}")
    print(f"   ONNX output shape: {onnx_output.shape}")
    print(f"   Maximum difference: {diff:.6f}")

    if diff < 1e-4:
        print(f"   ✅ Outputs match! (diff < 1e-4)")
    else:
        print(f"   ⚠️ Warning: Outputs differ by {diff:.6f}")

    return diff


def save_model_info(onnx_path, classes, inference_time, save_path):
    """Save model information for deployment"""

    model_info = {
        'onnx_model_path': str(onnx_path),
        'classes': classes,
        'num_classes': len(classes),
        'input_size': 224,
        'input_name': 'input',
        'output_name': 'output',
        'average_inference_time_ms': float(inference_time),
        'normalization': {
            'mean': [0.485, 0.456, 0.406],
            'std': [0.229, 0.224, 0.225]
        }
    }

    with open(save_path, 'w') as f:
        json.dump(model_info, f, indent=2)

    print(f"\n✅ Model info saved to: {save_path}")


def main():
    """Main conversion pipeline"""

    print("\n" + "=" * 60)
    print("PYTORCH TO ONNX CONVERSION")
    print("=" * 60)

    # Paths
    MODEL_PATH = Path('models/best_model.pth')
    ONNX_PATH = Path('models/best_model.onnx')
    INFO_PATH = Path('models/model_info.json')

    # Check if model exists
    if not MODEL_PATH.exists():
        print(f"❌ Error: Model not found at {MODEL_PATH}")
        print("   Please train the model first: python src/train.py")
        return

    # Convert to ONNX
    onnx_path, classes = convert_to_onnx(MODEL_PATH, ONNX_PATH)

    # Test ONNX inference
    inference_time = test_onnx_inference(ONNX_PATH, classes)

    # Compare PyTorch vs ONNX
    compare_pytorch_onnx(MODEL_PATH, ONNX_PATH)

    # Save model info
    save_model_info(ONNX_PATH, classes, inference_time, INFO_PATH)

    print("\n" + "=" * 60)
    print("✅ CONVERSION COMPLETE!")
    print("=" * 60)
    print(f"\n📦 Files created:")
    print(f"   - ONNX model: {ONNX_PATH}")
    print(f"   - Model info: {INFO_PATH}")



if __name__ == '__main__':
    main()