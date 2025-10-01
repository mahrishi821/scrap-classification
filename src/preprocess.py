import os
import shutil
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
import json


class MaterialDataset(Dataset):
    """Custom Dataset for material classification"""

    def __init__(self, image_paths, labels, transform=None):
        self.image_paths = image_paths
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.image_paths)

    def __getitem__(self, idx):
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


def create_data_splits(data_dir, output_dir, train_ratio=0.7, val_ratio=0.15, test_ratio=0.15):
    """
    Split dataset into train/val/test sets

    Args:
        data_dir: Path to dataset directory with class folders
        output_dir: Path to save split information
        train_ratio: Proportion for training set
        val_ratio: Proportion for validation set
        test_ratio: Proportion for test set
    """

    print("=" * 60)
    print("CREATING DATA SPLITS")
    print("=" * 60)

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Get all classes
    classes = sorted([d.name for d in data_dir.iterdir() if d.is_dir()])
    print(f"\n📦 Found {len(classes)} classes: {classes}")

    # Create class to index mapping
    class_to_idx = {cls_name: idx for idx, cls_name in enumerate(classes)}

    # Collect all image paths and labels
    all_images = []
    all_labels = []
    class_counts = {}

    for cls_name in classes:
        cls_path = data_dir / cls_name
        images = list(cls_path.glob('*.jpg')) + list(cls_path.glob('*.png'))

        class_counts[cls_name] = len(images)

        for img_path in images:
            all_images.append(str(img_path))
            all_labels.append(class_to_idx[cls_name])

    print(f"\n📊 Dataset Statistics:")
    print(f"   Total images: {len(all_images)}")
    for cls_name, count in class_counts.items():
        print(f"   - {cls_name}: {count} images")

    # Split data
    # First split: train + (val + test)
    train_images, temp_images, train_labels, temp_labels = train_test_split(
        all_images, all_labels,
        test_size=(val_ratio + test_ratio),
        stratify=all_labels,
        random_state=42
    )

    # Second split: val + test
    val_images, test_images, val_labels, test_labels = train_test_split(
        temp_images, temp_labels,
        test_size=test_ratio / (val_ratio + test_ratio),
        stratify=temp_labels,
        random_state=42
    )

    print(f"\n✂️ Split Results:")
    print(f"   Training: {len(train_images)} images ({len(train_images) / len(all_images) * 100:.1f}%)")
    print(f"   Validation: {len(val_images)} images ({len(val_images) / len(all_images) * 100:.1f}%)")
    print(f"   Testing: {len(test_images)} images ({len(test_images) / len(all_images) * 100:.1f}%)")

    # Save splits
    splits = {
        'train': {'images': train_images, 'labels': train_labels},
        'val': {'images': val_images, 'labels': val_labels},
        'test': {'images': test_images, 'labels': test_labels},
        'classes': classes,
        'class_to_idx': class_to_idx
    }

    # Save as JSON
    splits_serializable = {
        'train': {'images': train_images, 'labels': [int(l) for l in train_labels]},
        'val': {'images': val_images, 'labels': [int(l) for l in val_labels]},
        'test': {'images': test_images, 'labels': [int(l) for l in test_labels]},
        'classes': classes,
        'class_to_idx': class_to_idx
    }

    with open(output_dir / 'data_splits.json', 'w') as f:
        json.dump(splits_serializable, f, indent=2)

    print(f"\n✅ Data splits saved to: {output_dir / 'data_splits.json'}")

    return splits


def get_transforms(img_size=224):
    """
    Get data augmentation transforms

    Args:
        img_size: Target image size for model input
    """

    # Training transforms with augmentation
    train_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
        transforms.RandomAffine(degrees=0, translate=(0.1, 0.1)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    # Validation/Test transforms (no augmentation)
    val_transform = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225])
    ])

    return train_transform, val_transform


def create_dataloaders(splits, batch_size=32, img_size=224, num_workers=2):
    """
    Create PyTorch DataLoaders

    Args:
        splits: Dictionary containing train/val/test splits
        batch_size: Batch size for training
        img_size: Image size for model input
        num_workers: Number of worker threads for data loading
    """

    print("\n" + "=" * 60)
    print("CREATING DATALOADERS")
    print("=" * 60)

    train_transform, val_transform = get_transforms(img_size)

    # Create datasets
    train_dataset = MaterialDataset(
        splits['train']['images'],
        splits['train']['labels'],
        transform=train_transform
    )

    val_dataset = MaterialDataset(
        splits['val']['images'],
        splits['val']['labels'],
        transform=val_transform
    )

    test_dataset = MaterialDataset(
        splits['test']['images'],
        splits['test']['labels'],
        transform=val_transform
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    print(f"\n✅ DataLoaders created:")
    print(f"   Train batches: {len(train_loader)}")
    print(f"   Val batches: {len(val_loader)}")
    print(f"   Test batches: {len(test_loader)}")
    print(f"   Batch size: {batch_size}")

    return train_loader, val_loader, test_loader


def visualize_augmentation(data_dir, output_dir, num_samples=5):
    """
    Visualize augmentation effects on sample images

    Args:
        data_dir: Path to dataset
        output_dir: Path to save visualization
        num_samples: Number of samples to visualize
    """

    print("\n" + "=" * 60)
    print("VISUALIZING AUGMENTATION")
    print("=" * 60)

    data_dir = Path(data_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_transform, _ = get_transforms()

    # Get sample images from first class
    first_class = sorted([d for d in data_dir.iterdir() if d.is_dir()])[0]
    sample_images = list(first_class.glob('*.jpg'))[:num_samples]

    fig, axes = plt.subplots(num_samples, 4, figsize=(12, 3 * num_samples))

    for i, img_path in enumerate(sample_images):
        # Load original image
        img = Image.open(img_path).convert('RGB')

        # Show original
        axes[i, 0].imshow(img)
        axes[i, 0].set_title('Original')
        axes[i, 0].axis('off')

        # Show 3 augmented versions
        for j in range(1, 4):
            # Apply transform and convert back to displayable format
            transformed = train_transform(img)

            # Denormalize for visualization
            mean = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)
            img_display = transformed * std + mean
            img_display = torch.clamp(img_display, 0, 1)
            img_display = img_display.permute(1, 2, 0).numpy()

            axes[i, j].imshow(img_display)
            axes[i, j].set_title(f'Augmented {j}')
            axes[i, j].axis('off')

    plt.tight_layout()
    save_path = output_dir / 'augmentation_samples.png'
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    print(f"\n✅ Augmentation visualization saved to: {save_path}")
    plt.close()


def main():
    """Main preprocessing pipeline"""

    # Configuration
    DATA_DIR = 'data/dataset'
    OUTPUT_DIR = 'data/processed/'
    BATCH_SIZE = 32
    IMG_SIZE = 224

    print("\n" + "=" * 60)
    print("MATERIAL CLASSIFICATION - DATA PREPROCESSING")
    print("=" * 60)

    # Create data splits
    splits = create_data_splits(DATA_DIR, OUTPUT_DIR)

    # Visualize augmentation
    visualize_augmentation(DATA_DIR, OUTPUT_DIR)

    # Create dataloaders
    train_loader, val_loader, test_loader = create_dataloaders(
        splits,
        batch_size=BATCH_SIZE,
        img_size=IMG_SIZE
    )

    print("\n" + "=" * 60)
    print("✅ PREPROCESSING COMPLETE!")
    print("=" * 60)
    print(f"\nNext steps:")
    print(f"1. Review data splits in: {OUTPUT_DIR}/data_splits.json")
    print(f"2. Check augmentation samples in: {OUTPUT_DIR}/augmentation_samples.png")


    return train_loader, val_loader, test_loader, splits


if __name__ == '__main__':
    main()