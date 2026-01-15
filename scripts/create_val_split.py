#!/usr/bin/env python3
"""
Create validation split for Imagebits dataset.

This script splits the training data into train and validation sets,
creating a new folder structure:
    imagebits/
        train/   (reduced)
        val/     (new)
        test/    (unchanged)

Usage:
    python scripts/create_val_split.py --val_ratio 0.15
    python scripts/create_val_split.py --val_ratio 0.2 --seed 42
"""

import argparse
import shutil
import random
from pathlib import Path
from collections import defaultdict


def create_validation_split(
    dataset_path: Path,
    val_ratio: float = 0.15,
    seed: int = 42,
    copy_files: bool = False
):
    """
    Split training data into train and validation sets.
    
    Args:
        dataset_path: Path to the dataset (e.g., imagebits/)
        val_ratio: Fraction of training data to use for validation (default: 0.15)
        seed: Random seed for reproducibility
        copy_files: If True, copy files instead of moving them
    """
    random.seed(seed)
    
    train_path = dataset_path / 'train'
    val_path = dataset_path / 'val'
    
    if not train_path.exists():
        raise ValueError(f"Train directory not found: {train_path}")
    
    if val_path.exists():
        print(f"Warning: Validation directory already exists: {val_path}")
        response = input("Do you want to delete it and create a new split? (y/n): ")
        if response.lower() != 'y':
            print("Aborted.")
            return
        shutil.rmtree(val_path)
    
    # Create val directory
    val_path.mkdir(exist_ok=True)
    
    # Statistics
    stats = defaultdict(lambda: {'train': 0, 'val': 0, 'original': 0})
    
    # Process each class folder
    for class_folder in sorted(train_path.iterdir()):
        if not class_folder.is_dir():
            continue
        
        class_name = class_folder.name
        
        # Get all images
        images = list(class_folder.glob('*.png')) + list(class_folder.glob('*.jpg')) + list(class_folder.glob('*.jpeg'))
        
        if not images:
            print(f"  Warning: No images found in {class_folder}")
            continue
        
        stats[class_name]['original'] = len(images)
        
        # Shuffle and split
        random.shuffle(images)
        n_val = int(len(images) * val_ratio)
        
        val_images = images[:n_val]
        train_images = images[n_val:]
        
        # Create class folder in val
        val_class_path = val_path / class_name
        val_class_path.mkdir(exist_ok=True)
        
        # Move/copy validation images
        for img_path in val_images:
            dest = val_class_path / img_path.name
            if copy_files:
                shutil.copy2(img_path, dest)
            else:
                shutil.move(str(img_path), str(dest))
        
        stats[class_name]['val'] = len(val_images)
        stats[class_name]['train'] = len(train_images)
    
    # Print summary
    print("\n" + "=" * 60)
    print("VALIDATION SPLIT CREATED")
    print("=" * 60)
    print(f"\nDataset: {dataset_path}")
    print(f"Validation ratio: {val_ratio:.0%}")
    print(f"Random seed: {seed}")
    print(f"Operation: {'Copy' if copy_files else 'Move'}")
    
    print("\n" + "-" * 60)
    print(f"{'Class':<15} {'Original':>10} {'Train':>10} {'Val':>10}")
    print("-" * 60)
    
    total_original = 0
    total_train = 0
    total_val = 0
    
    for class_name in sorted(stats.keys(), key=lambda x: int(x) if x.isdigit() else x):
        s = stats[class_name]
        print(f"{class_name:<15} {s['original']:>10} {s['train']:>10} {s['val']:>10}")
        total_original += s['original']
        total_train += s['train']
        total_val += s['val']
    
    print("-" * 60)
    print(f"{'TOTAL':<15} {total_original:>10} {total_train:>10} {total_val:>10}")
    print("=" * 60)
    
    print(f"\n✓ Validation set created at: {val_path}")
    print(f"  - Train images: {total_train}")
    print(f"  - Val images: {total_val}")


def restore_original_split(dataset_path: Path):
    """
    Restore original train split by moving val images back to train.
    
    Args:
        dataset_path: Path to the dataset
    """
    train_path = dataset_path / 'train'
    val_path = dataset_path / 'val'
    
    if not val_path.exists():
        print("No validation directory found. Nothing to restore.")
        return
    
    # Move all val images back to train
    for class_folder in val_path.iterdir():
        if not class_folder.is_dir():
            continue
        
        class_name = class_folder.name
        train_class_path = train_path / class_name
        
        if not train_class_path.exists():
            print(f"Warning: Train class folder not found: {train_class_path}")
            continue
        
        images = list(class_folder.glob('*.png')) + list(class_folder.glob('*.jpg')) + list(class_folder.glob('*.jpeg'))
        
        for img_path in images:
            dest = train_class_path / img_path.name
            shutil.move(str(img_path), str(dest))
        
        print(f"  Restored {len(images)} images to {class_name}")
    
    # Remove empty val directory
    shutil.rmtree(val_path)
    print(f"\n✓ Restored original split. Removed {val_path}")


def main():
    parser = argparse.ArgumentParser(description='Create validation split for dataset')
    parser.add_argument('--dataset', type=str, default='imagebits',
                       help='Dataset name (imagebits)')
    parser.add_argument('--data_dir', type=str, default=None,
                       help='Path to data directory')
    parser.add_argument('--val_ratio', type=float, default=0.15,
                       help='Fraction of training data for validation (default: 0.15)')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed for reproducibility')
    parser.add_argument('--copy', action='store_true',
                       help='Copy files instead of moving them')
    parser.add_argument('--restore', action='store_true',
                       help='Restore original split (move val back to train)')
    
    args = parser.parse_args()
    
    # Setup path
    if args.data_dir:
        dataset_path = Path(args.data_dir)
    else:
        base_path = Path(__file__).parent.parent
        dataset_path = base_path / args.dataset
    
    if not dataset_path.exists():
        print(f"Error: Dataset not found at {dataset_path}")
        return
    
    if args.restore:
        restore_original_split(dataset_path)
    else:
        create_validation_split(
            dataset_path,
            val_ratio=args.val_ratio,
            seed=args.seed,
            copy_files=args.copy
        )


if __name__ == '__main__':
    main()
