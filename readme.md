# Material Classification System

A deep learning-based system for automated material classification using computer vision, designed for conveyor belt sorting applications.

## Overview

This system classifies materials into 6 categories: **cardboard, glass, metal, paper, plastic, and trash** using a MobileNetV2-based neural network optimized for real-time inference.

## Key Metrics

- **Test Accuracy**: 89.47%
- **Training Time**: 40.46 minutes (15 epochs)
- **Average Inference Time**: ~4ms per frame
- **Throughput**: ~239 FPS capability
- **Model Size**: Lightweight ONNX format

## Performance by Class

| Material  | Precision | Recall | F1-Score | Support |
|-----------|-----------|--------|----------|---------|
| Cardboard | 0.917     | 0.917  | 0.917    | 60      |
| Glass     | 0.892     | 0.868  | 0.880    | 76      |
| Metal     | 0.900     | 0.871  | 0.885    | 62      |
| Paper     | 0.923     | 0.944  | 0.933    | 89      |
| Plastic   | 0.863     | 0.863  | 0.863    | 73      |
| Trash     | 0.818     | 0.900  | 0.857    | 20      |

**Overall Accuracy**: 89.47%

## Project Structure

```
material-classification/
├── data/
│   ├── dataset/              # Raw images organized by class
│   │   ├── cardboard/
│   │   ├── glass/
│   │   ├── metal/
│   │   ├── paper/
│   │   ├── plastic/
│   │   └── trash/
│   └── processed/            # Data splits and preprocessed files
│       └── data_splits.json
├── models/
│   ├── best_model.pth        # Trained PyTorch model
│   ├── best_model.onnx       # Converted ONNX model
│   └── model_info.json       # Model metadata
├── results/
│   ├── training_history.png          # Training curves
│   ├── confusion_matrix.png          # Confusion matrix
│   ├── training_metrics.json         # Performance metrics
│   ├── classification_report.txt     # Detailed report
│   ├── conveyor_results_*.csv        # Simulation results
│   ├── retraining_queue_*.csv        # Low confidence samples
│   └── manual_review_queue_*.csv     # Manual review queue
└── src/
    ├── preprocess.py         # Data preprocessing and augmentation
    ├── train.py              # Model training pipeline
    ├── convert_to_onnx.py    # PyTorch to ONNX conversion
    ├── inference.py          # Inference engine
    └── simulate.py           # Conveyor belt simulation
```

## Installation

### Requirements

- Python 3.8+
- CUDA-capable GPU (optional, for faster training)

### Setup

```bash
# Clone repository
git clone <repository-url>
cd scrap-classification

# Install dependencies
pip install torch torchvision
pip install onnxruntime  # or onnxruntime-gpu for GPU support
pip install pillow numpy pandas matplotlib seaborn scikit-learn tqdm
```

## Usage

### 1. Data Preprocessing

```bash
python src/preprocess.py
```

**What it does:**
- Splits dataset into train/validation/test sets (70/15/15)
- Applies data augmentation for training set
- Generates visualization of augmentation effects
- Creates `data_splits.json` for reproducibility

### 2. Model Training

```bash
python src/train.py
```

**What it does:**
- Loads MobileNetV2 pretrained on ImageNet
- Fine-tunes with transfer learning
- Tracks training/validation metrics
- Saves best model based on validation accuracy
- Generates training history plots and confusion matrix

**Training Configuration:**
- Epochs: 15
- Batch size: 32
- Learning rate: 0.001
- Optimizer: Adam
- Scheduler: ReduceLROnPlateau

### 3. Convert to ONNX

```bash
python src/convert_to_onnx.py
```

**What it does:**
- Converts PyTorch model to ONNX format
- Verifies output consistency
- Benchmarks inference speed
- Creates `model_info.json` with deployment metadata

### 4. Single Image Inference

```python
from inference import single_image_inference

result = single_image_inference('path/to/image.jpg')
print(f"Predicted Class: {result['predicted_class']}")
print(f"Confidence: {result['confidence']:.2%}")
print(f"Inference Time: {result['inference_time_ms']:.2f}ms")
```

### 5. Conveyor Belt Simulation

```bash
python src/simulate.py
```

**Configuration** (edit in `simulate.py`):
```python
FRAME_INTERVAL = 0.5      # seconds between frames
MAX_FRAMES = 50           # number of frames to process
CONFIDENCE_THRESHOLD = 0.7 # threshold for low confidence flag
```

**Output files:**
- `conveyor_results_*.csv`: Complete prediction log
- `retraining_queue_*.csv`: Samples for retraining
- `manual_review_queue_*.csv`: Low confidence predictions

## Simulation Results

Based on a 50-frame test run:

- **Total Frames Processed**: 50
- **Classification Accuracy**: 100% (all predictions matched true class)
- **Low Confidence Detections**: 2 (4%)
- **Average Inference Time**: 4.18ms per frame
- **Throughput**: 239 FPS

### Low Confidence Samples

Samples flagged for manual review (confidence < 70%):

| Frame | Image | True Class | Predicted | Confidence | Status |
|-------|-------|------------|-----------|------------|--------|
| 27 | cardboard346.jpg | cardboard | cardboard | 62.24% | Correct but low confidence |
| 30 | metal375.jpg | metal | metal | 68.60% | Correct but low confidence |

These samples are correctly classified but with lower confidence, indicating potential edge cases or image quality issues.

## Model Architecture

**Base Model**: MobileNetV2 (pretrained on ImageNet)

**Transfer Learning Strategy**:
- First 10 layers: Frozen (feature extraction)
- Remaining layers: Fine-tuned on material dataset
- Final classifier: Replaced with 6-class output

**Architecture Details**:
- Input: 224×224×3 RGB images
- Backbone: MobileNetV2 feature extractor
- Classifier: Dropout(0.2) + Linear(1280 → 6)
- Output: 6-class softmax probabilities

## Data Augmentation

**Training Transforms**:
- Resize to 224×224
- Random horizontal flip (p=0.5)
- Random rotation (±15°)
- Color jitter (brightness, contrast, saturation ±20%)
- Random affine translation (±10%)
- ImageNet normalization

**Validation/Test Transforms**:
- Resize to 224×224
- ImageNet normalization only

## Key Features

### Active Learning Pipeline
- Automatically identifies low-confidence predictions
- Generates retraining queue for continuous improvement
- Tracks misclassification patterns

### Manual Override System
- Flags predictions below confidence threshold
- Creates review queue for human verification
- Supports quality control feedback loop

### Production-Ready Deployment
- ONNX Runtime for cross-platform support
- Lightweight model (~14MB)
- GPU and CPU execution providers
- Real-time inference capability

## Common Misclassifications

Based on confusion matrix analysis:

| True Class | Predicted As | Count | Notes |
|------------|--------------|-------|-------|
| Glass | Plastic | 9 | Most common confusion |
| Metal | Glass | 4 | Reflective surface similarity |
| Metal | Trash | 3 | Damaged/rusted metal |
| Cardboard | Paper | 3 | Similar texture/color |

**Recommendations**:
- Collect more diverse glass/plastic samples
- Add examples of damaged/rusted metal
- Include varied lighting conditions

