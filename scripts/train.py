#!/usr/bin/env python3
"""
Training script for image classification models.

Usage:
    python scripts/train.py --experiment mlp_aug
    python scripts/train.py --experiment deepconvnet_bn_aug --epochs 100
    python scripts/train.py --list  # List all available experiments
    python scripts/train.py --all   # Train all experiments
    
Examples:
    # Train MLP with augmentation
    python scripts/train.py -e mlp_aug
    
    # Train DeepConvNet with BatchNorm, custom epochs
    python scripts/train.py -e deepconvnet_bn_aug --epochs 100 --lr 0.0005
    
    # Train multiple experiments
    python scripts/train.py -e mlp_aug mlp_no_aug deepconvnet_bn_aug
"""

import sys
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models import MLP, DeepConvNet, EmptyNorm, CustomSEResNet, SEBasicBlock, CustomDenseNet
from src.data import ImagebitsDataset, LandPatchesDataset, get_transforms
from src.training import Trainer, set_seed, count_parameters
from src.configs import get_experiment_config, list_experiments, EXPERIMENTS


# Constants
IMG_SIZE_IMAGEBITS = 96
IMG_SIZE_LAND_PATCHES = 64
NUM_CLASSES = 10
BATCH_SIZE = 64
NUM_WORKERS = 4


def get_default_img_size(dataset_name: str) -> int:
    """Get default image size for a dataset."""
    if dataset_name == 'imagebits':
        return IMG_SIZE_IMAGEBITS
    return IMG_SIZE_LAND_PATCHES


def create_model(config, num_classes=NUM_CLASSES, img_size=None):
    """Create model based on configuration.
    
    Args:
        config: Experiment configuration dict
        num_classes: Number of output classes
        img_size: Image size (required for MLP input size calculation)
    """
    model_type = config['model']
    
    if img_size is None:
        raise ValueError("img_size must be specified for model creation")
    
    if model_type == 'mlp':
        return MLP(
            num_classes=num_classes,
            input_size=3 * img_size * img_size,
            hidden_sizes=[512, 256],
            dropout=0.5
        )
    
    elif model_type == 'deepconvnet':
        norm_layer = nn.BatchNorm2d if config.get('batch_norm', True) else EmptyNorm
        return DeepConvNet(
            norm_layer=norm_layer,
            num_classes=num_classes
        )
    
    elif model_type == 'seresnet':
        layers = config.get('layers', [2, 2, 2, 2])
        return CustomSEResNet(
            block=SEBasicBlock,
            layers=layers,
            num_classes=num_classes
        )
    
    elif model_type == 'densenet':
        return CustomDenseNet(
            growth_rate=config.get('growth_rate', 12),
            block_config=config.get('block_config', (4, 6, 8)),
            num_classes=num_classes
        )
    
    else:
        raise ValueError(f"Unknown model type: {model_type}")


def train_experiment(experiment_name, data_path, checkpoint_dir, device, dataset_name='imagebits', img_size=None, overrides=None):
    """Train a single experiment.
    
    Args:
        experiment_name: Name of experiment config
        data_path: Path to dataset
        checkpoint_dir: Directory for checkpoints
        device: torch.device
        dataset_name: Name of dataset ('imagebits' or 'land_patches')
        img_size: Image size override (defaults to native dataset size)
        overrides: Dict of config overrides (e.g., {'epochs': 100})
    """
    # Get config and apply overrides
    config = get_experiment_config(experiment_name)
    if overrides:
        config.update(overrides)
    
    # Determine image size
    if img_size is None:
        img_size = get_default_img_size(dataset_name)
    
    # Include dataset name in the saved file names
    config['name'] = f"{experiment_name}_{dataset_name}"
    config['dataset'] = dataset_name
    config['img_size'] = img_size
    
    print(f"\n{'='*70}")
    print(f"Experiment: {experiment_name}")
    print(f"Dataset: {dataset_name}")
    print(f"Image Size: {img_size}x{img_size}")
    print(f"Description: {config.get('description', 'N/A')}")
    print(f"{'='*70}")
    
    # Create transforms
    augment = config.get('augmentation', True)
    resize = (img_size, img_size) if img_size != get_default_img_size(dataset_name) else None
    train_transform = get_transforms(dataset=dataset_name, augment=augment, resize=resize)
    test_transform = get_transforms(dataset=dataset_name, augment=False, resize=resize)

    # Create datasets based on dataset type
    if dataset_name == 'imagebits':
        # Imagebits: train/val/test splits
        val_path = Path(data_path) / 'val'
        if not val_path.exists():
            raise FileNotFoundError(
                f"Validation split not found at {val_path}.\n"
                "Run 'python scripts/create_val_split.py' to create the validation split."
            )
        train_dataset = ImagebitsDataset(data_path, split='train', transform=train_transform)
        val_dataset = ImagebitsDataset(data_path, split='val', transform=test_transform)
        test_dataset = ImagebitsDataset(data_path, split='test', transform=test_transform)
    else:
        # Land patches: train/val/test splits
        train_dataset = LandPatchesDataset(data_path, split='train', transform=train_transform)
        val_dataset = LandPatchesDataset(data_path, split='val', transform=test_transform)
        test_dataset = LandPatchesDataset(data_path, split='test', transform=test_transform)

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=True, 
        num_workers=NUM_WORKERS,
        pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=BATCH_SIZE, 
        shuffle=False, 
        num_workers=NUM_WORKERS,
        pin_memory=True
    )
    
    # Create model
    model = create_model(config, img_size=img_size)
    print(f"Model: {config['model']} ({count_parameters(model):,} parameters)")
    
    # Create trainer and train
    trainer = Trainer(model, device, checkpoint_dir=checkpoint_dir)
    history, best_val_acc = trainer.train(train_loader, val_loader, config)
    
    # Final test evaluation
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )
    # Load best model and evaluate on test set
    trainer.load_checkpoint(checkpoint_dir / f"{config['name']}_best.pth")
    test_loss, test_acc, test_f1, _, _ = trainer.evaluate(test_loader)
    print(f"\nFinal Test Set Evaluation:")
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print(f"  Test F1 Score: {test_f1:.4f}")
    
    # Save test results to history file
    trainer.save_test_metrics(test_acc, test_f1, config['name'])

    return history, best_val_acc, test_acc


def main():
    parser = argparse.ArgumentParser(
        description='Train image classification models',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('-e', '--experiment', nargs='+', 
                        help='Experiment name(s) to run')
    parser.add_argument('--list', action='store_true',
                        help='List all available experiments')
    parser.add_argument('--all', action='store_true',
                        help='Train all experiments')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--batch-size', type=int, default=BATCH_SIZE,
                        help='Batch size')
    parser.add_argument('--dataset', type=str, default='imagebits',
                        choices=['imagebits', 'land_patches'],
                        help='Dataset name (imagebits or land_patches)')
    parser.add_argument('--img-size', type=int, default=None,
                        help='Image size override (defaults to 96 for imagebits, 64 for land_patches)')
    parser.add_argument('--data-path', type=str, 
                        default=None,
                        help='Path to dataset (defaults to dataset name)')
    parser.add_argument('--checkpoint-dir', type=str,
                        default='checkpoints',
                        help='Directory for checkpoints')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # List experiments and exit
    if args.list:
        list_experiments()
        return
    
    # Determine experiments to run
    if args.all:
        experiments = list(EXPERIMENTS.keys())
    elif args.experiment:
        experiments = args.experiment
    else:
        parser.print_help()
        print("\nError: Please specify --experiment, --all, or --list")
        return
    
    # Setup
    set_seed(args.seed)
    
    if args.device:
        device = torch.device(args.device)
    else:
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Build overrides
    overrides = {}
    if args.epochs is not None:
        overrides['epochs'] = args.epochs
    if args.lr is not None:
        overrides['lr'] = args.lr
    
    # Handle relative paths
    script_dir = Path(__file__).parent.parent
    dataset_name = args.dataset
    data_path = script_dir / (args.data_path if args.data_path else dataset_name)
    checkpoint_dir = script_dir / args.checkpoint_dir
    
    # Train experiments
    results = {}
    for exp_name in experiments:
        try:
            history, best_val_acc, test_acc = train_experiment(
                exp_name, 
                data_path, 
                checkpoint_dir, 
                device,
                dataset_name=dataset_name,
                img_size=args.img_size,
                overrides=overrides
            )
            results[exp_name] = {"val_acc": best_val_acc, "test_acc": test_acc}
        except Exception as e:
            print(f"Error training {exp_name}: {e}")
            results[exp_name] = None
    
    # Print summary
    print("\n" + "=" * 70)
    print("TRAINING SUMMARY")
    print("=" * 70)
    print(f"{'Experiment':<35} {'Best Val Acc':>14} {'Test Acc':>12}")
    for exp_name, res in results.items():
        if isinstance(res, dict):
            va = res['val_acc']
            ta = res['test_acc']
            ta_str = f"{ta:.2f}%" if ta is not None else "-"
            print(f"{exp_name:<35} {va:>13.2f}% {ta_str:>12}")
        else:
            print(f"{exp_name:<35} {'FAILED':>14} {'-':>12}")
    print("=" * 70)

if __name__ == '__main__':
    main()
