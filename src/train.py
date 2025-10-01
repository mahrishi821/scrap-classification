"""
Training Script for Material Classification Model
Uses MobileNetV2 with transfer learning for efficient training
"""

import os
import json
import time
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

import torch
import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torchvision import models
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
from tqdm import tqdm

# Import from preprocess
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from preprocess import create_dataloaders


class MaterialClassifier(nn.Module):
    """MobileNetV2-based classifier for material classification"""

    def __init__(self, num_classes=6, pretrained=True):
        super(MaterialClassifier, self).__init__()

        # Load pretrained MobileNetV2
        self.model = models.mobilenet_v2(pretrained=pretrained)

        # Freeze early layers for transfer learning
        for param in self.model.features[:10].parameters():
            param.requires_grad = False

        # Replace final classifier
        in_features = self.model.classifier[1].in_features
        self.model.classifier = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.model(x)


def train_epoch(model, train_loader, criterion, optimizer, device):
    """Train for one epoch"""
    model.train()
    running_loss = 0.0
    correct = 0
    total = 0

    pbar = tqdm(train_loader, desc='Training', leave=False)
    for inputs, labels in pbar:
        inputs, labels = inputs.to(device), labels.to(device)

        # Zero gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(inputs)
        loss = criterion(outputs, labels)

        # Backward pass
        loss.backward()
        optimizer.step()

        # Statistics
        running_loss += loss.item() * inputs.size(0)
        _, predicted = torch.max(outputs, 1)
        total += labels.size(0)
        correct += (predicted == labels).sum().item()

        # Update progress bar
        pbar.set_postfix({
            'loss': f'{loss.item():.4f}',
            'acc': f'{100. * correct / total:.2f}%'
        })

    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc


def validate(model, val_loader, criterion, device):
    """Validate the model"""
    model.eval()
    running_loss = 0.0
    correct = 0
    total = 0

    all_preds = []
    all_labels = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc='Validation', leave=False)
        for inputs, labels in pbar:
            inputs, labels = inputs.to(device), labels.to(device)

            # Forward pass
            outputs = model(inputs)
            loss = criterion(outputs, labels)

            # Statistics
            running_loss += loss.item() * inputs.size(0)
            _, predicted = torch.max(outputs, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

            # Store predictions
            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())

            pbar.set_postfix({
                'loss': f'{loss.item():.4f}',
                'acc': f'{100. * correct / total:.2f}%'
            })

    epoch_loss = running_loss / total
    epoch_acc = 100. * correct / total

    return epoch_loss, epoch_acc, all_preds, all_labels


def plot_training_history(history, save_path):
    """Plot training and validation metrics"""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history['train_loss']) + 1)

    # Plot loss
    ax1.plot(epochs, history['train_loss'], 'b-', label='Training Loss', linewidth=2)
    ax1.plot(epochs, history['val_loss'], 'r-', label='Validation Loss', linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=12)
    ax1.set_ylabel('Loss', fontsize=12)
    ax1.set_title('Training and Validation Loss', fontsize=14, fontweight='bold')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Plot accuracy
    ax2.plot(epochs, history['train_acc'], 'b-', label='Training Accuracy', linewidth=2)
    ax2.plot(epochs, history['val_acc'], 'r-', label='Validation Accuracy', linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=12)
    ax2.set_ylabel('Accuracy (%)', fontsize=12)
    ax2.set_title('Training and Validation Accuracy', fontsize=14, fontweight='bold')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Training history plot saved to: {save_path}")


def plot_confusion_matrix(y_true, y_pred, classes, save_path):
    """Plot confusion matrix"""
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=classes, yticklabels=classes,
                cbar_kws={'label': 'Count'})
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.title('Confusion Matrix', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"✅ Confusion matrix saved to: {save_path}")


def evaluate_model(model, test_loader, device, classes, save_dir):
    """Evaluate model on test set"""
    print("\n" + "=" * 60)
    print("EVALUATING ON TEST SET")
    print("=" * 60)

    model.eval()
    all_preds = []
    all_labels = []

    with torch.no_grad():
        for inputs, labels in tqdm(test_loader, desc='Testing'):
            inputs = inputs.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)

            all_preds.extend(predicted.cpu().numpy())
            all_labels.extend(labels.numpy())

    # Calculate metrics
    accuracy = accuracy_score(all_labels, all_preds)
    print(f"\n🎯 Test Accuracy: {accuracy * 100:.2f}%\n")

    # Classification report
    report = classification_report(all_labels, all_preds,
                                   target_names=classes,
                                   digits=4)
    print("📊 Classification Report:")
    print(report)

    # Save report
    with open(save_dir / 'classification_report.txt', 'w') as f:
        f.write(f"Test Accuracy: {accuracy * 100:.2f}%\n\n")
        f.write(report)

    # Plot confusion matrix
    plot_confusion_matrix(all_labels, all_preds, classes,
                          save_dir / 'confusion_matrix.png')

    return accuracy, all_preds, all_labels


def save_model(model, save_path, classes):
    """Save trained model"""
    save_dict = {
        'model_state_dict': model.state_dict(),
        'classes': classes,
        'num_classes': len(classes)
    }
    torch.save(save_dict, save_path)
    print(f"✅ Model saved to: {save_path}")


def train_model(train_loader, val_loader, test_loader, classes,
                epochs=15, lr=0.001, device='cuda'):
    """Main training function"""

    print("\n" + "=" * 60)
    print("STARTING TRAINING")
    print("=" * 60)
    print(f"Device: {device}")
    print(f"Number of classes: {len(classes)}")
    print(f"Classes: {classes}")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    print(f"Epochs: {epochs}")
    print(f"Learning rate: {lr}")

    # Initialize model
    model = MaterialClassifier(num_classes=len(classes), pretrained=True)
    model = model.to(device)

    # Loss and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    # scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
    #                               patience=3, verbose=True) // upgrade the torch when traing in the gpu
    scheduler = ReduceLROnPlateau(optimizer, mode='max', factor=0.5,
                                  patience=3)

    # Training history
    history = {
        'train_loss': [],
        'train_acc': [],
        'val_loss': [],
        'val_acc': []
    }

    best_val_acc = 0.0
    best_model_path = Path('models/best_model.pth')
    best_model_path.parent.mkdir(parents=True, exist_ok=True)

    # Training loop
    start_time = time.time()

    for epoch in range(epochs):
        print(f"\n{'=' * 60}")
        print(f"Epoch {epoch + 1}/{epochs}")
        print(f"{'=' * 60}")

        # Train
        train_loss, train_acc = train_epoch(model, train_loader, criterion,
                                            optimizer, device)

        # Validate
        val_loss, val_acc, val_preds, val_labels = validate(model, val_loader,
                                                            criterion, device)

        # Update scheduler
        scheduler.step(val_acc)

        # Save history
        history['train_loss'].append(train_loss)
        history['train_acc'].append(train_acc)
        history['val_loss'].append(val_loss)
        history['val_acc'].append(val_acc)

        # Print epoch results
        print(f"\n📊 Epoch {epoch + 1} Results:")
        print(f"   Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.2f}%")
        print(f"   Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.2f}%")

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            save_model(model, best_model_path, classes)
            print(f"   ✨ New best model! Val Acc: {val_acc:.2f}%")

    training_time = time.time() - start_time
    print(f"\n⏱️ Total training time: {training_time / 60:.2f} minutes")
    print(f"🏆 Best validation accuracy: {best_val_acc:.2f}%")

    # Create results directory
    results_dir = Path('results/')
    results_dir.mkdir(exist_ok=True)

    # Plot training history
    plot_training_history(history, results_dir / 'training_history.png')

    # Load best model and evaluate
    print("\n" + "=" * 60)
    print("LOADING BEST MODEL FOR EVALUATION")
    print("=" * 60)

    checkpoint = torch.load(best_model_path)
    model.load_state_dict(checkpoint['model_state_dict'])

    # Evaluate on test set
    test_acc, test_preds, test_labels = evaluate_model(
        model, test_loader, device, classes, results_dir
    )

    # Save final metrics
    metrics = {
        'best_val_acc': float(best_val_acc),
        'test_acc': float(test_acc * 100),
        'training_time_minutes': float(training_time / 60),
        'epochs': epochs,
        'classes': classes
    }

    with open(results_dir / 'training_metrics.json', 'w') as f:
        json.dump(metrics, f, indent=2)

    print("\n" + "=" * 60)
    print("✅ TRAINING COMPLETE!")
    print("=" * 60)
    print(f"📁 Model saved to: {best_model_path}")
    print(f"📊 Results saved to: {results_dir}/")
    print(f"🎯 Final Test Accuracy: {test_acc * 100:.2f}%")

    return model, history, metrics


def main():
    """Main training pipeline"""

    print("\n" + "=" * 60)
    print("MATERIAL CLASSIFICATION - MODEL TRAINING")
    print("=" * 60)

    # Configuration
    SPLITS_PATH = 'data/processed/data_splits.json'
    BATCH_SIZE = 32
    IMG_SIZE = 224
    EPOCHS = 15
    LEARNING_RATE = 0.001
    DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'

    # Load splits
    print(f"\n📂 Loading data splits from: {SPLITS_PATH}")
    with open(SPLITS_PATH, 'r') as f:
        splits = json.load(f)

    classes = splits['classes']
    print(f"✅ Found {len(classes)} classes: {classes}")

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        splits,
        batch_size=BATCH_SIZE,
        img_size=IMG_SIZE,
        num_workers=2
    )

    # Train model
    model, history, metrics = train_model(
        train_loader, val_loader, test_loader, classes,
        epochs=EPOCHS, lr=LEARNING_RATE, device=DEVICE
    )

    print("\n Next steps:")
    print("1. Review training plots in: results/training_history.png")
    print("2. Check confusion matrix in: results/confusion_matrix.png")


    return model, metrics


if __name__ == '__main__':
    main()