#!/usr/bin/env python3
"""
Fine-tuning script for transfer learning from Imagebits to Land Patches.

Usage:
    python scripts/finetune.py --experiment deepconvnet_bn_finetune
    python scripts/finetune.py --experiment deepconvnet_bn_scratch
    python scripts/finetune.py --list
    
Examples:
    # Fine-tune DeepConvNet from Imagebits to Land Patches
    python scripts/finetune.py -e deepconvnet_bn_finetune
    
    # Train from scratch for comparison
    python scripts/finetune.py -e deepconvnet_bn_scratch
    
    # Fine-tune with frozen backbone (only train classifier)
    python scripts/finetune.py -e deepconvnet_bn_finetune_frozen
    
    # Run multiple experiments
    python scripts/finetune.py -e deepconvnet_bn_finetune deepconvnet_bn_scratch
"""

import sys
import json
import argparse
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.models import MLP, DeepConvNet, EmptyNorm, CustomSEResNet, SEBasicBlock, CustomDenseNet
from src.data import LandPatchesDataset, get_transforms
from src.training import Trainer, set_seed, count_parameters
from src.configs.finetune import get_finetune_config, list_finetune_experiments, FINETUNE_EXPERIMENTS


# Constants
NUM_CLASSES = 10
BATCH_SIZE = 64
NUM_WORKERS = 4


def create_model(config, num_classes=NUM_CLASSES):
    """Create model based on configuration."""
    model_type = config['model']
    
    if model_type == 'mlp':
        img_size = config.get('resize_to', 96)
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


def load_pretrained_weights(model, checkpoint_path, device, freeze_backbone=False):
    """Load pre-trained weights, excluding the final classifier.
    
    Args:
        model: Target model
        checkpoint_path: Path to pre-trained checkpoint
        device: torch.device
        freeze_backbone: If True, freeze all layers except classifier
        
    Returns:
        Number of layers loaded
    """
    print(f"Loading pre-trained weights from {checkpoint_path}")
    pretrained_dict = torch.load(checkpoint_path, map_location=device)
    
    # Get model state dict
    model_dict = model.state_dict()
    
    # Filter out classifier weights (fc layer)
    # This handles different classifier naming conventions
    classifier_keys = ['fc.weight', 'fc.bias', 'classifier.weight', 'classifier.bias']
    pretrained_dict = {
        k: v for k, v in pretrained_dict.items() 
        if k in model_dict and k not in classifier_keys
    }
    
    # Update model weights
    model_dict.update(pretrained_dict)
    model.load_state_dict(model_dict)
    
    print(f"Loaded {len(pretrained_dict)} layers from pre-trained model (excluding classifier)")
    
    # Initialize classifier randomly
    if hasattr(model, 'fc'):
        nn.init.xavier_uniform_(model.fc.weight)
        nn.init.zeros_(model.fc.bias)
        print("Initialized classifier (fc) with Xavier uniform")
    elif hasattr(model, 'classifier'):
        nn.init.xavier_uniform_(model.classifier.weight)
        nn.init.zeros_(model.classifier.bias)
        print("Initialized classifier with Xavier uniform")
    
    # Optionally freeze backbone
    if freeze_backbone:
        frozen_count = 0
        for name, param in model.named_parameters():
            if 'fc' not in name and 'classifier' not in name:
                param.requires_grad = False
                frozen_count += 1
        print(f"Froze {frozen_count} backbone parameters")
        trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"Trainable parameters: {trainable:,}")
    
    return len(pretrained_dict)


def finetune_experiment(experiment_name, data_path, checkpoint_dir, device, overrides=None):
    """Run a fine-tuning experiment.
    
    Args:
        experiment_name: Name of fine-tuning experiment config
        data_path: Path to Land Patches dataset
        checkpoint_dir: Directory for checkpoints
        device: torch.device
        overrides: Dict of config overrides
    """
    # Get config
    config = get_finetune_config(experiment_name)
    if overrides:
        config.update(overrides)
    
    # Set name to include target dataset
    target_dataset = config.get('target_dataset', 'land_patches')
    config['name'] = f"{experiment_name}_{target_dataset}"
    config['dataset'] = target_dataset
    
    print(f"\n{'='*70}")
    print(f"Experiment: {experiment_name}")
    print(f"Description: {config.get('description', 'N/A')}")
    if config.get('pretrained_checkpoint'):
        print(f"Pre-trained: {config['pretrained_checkpoint']}")
    else:
        print("Pre-trained: None (training from scratch)")
    print(f"{'='*70}")
    
    # Get resize target
    resize_to = config.get('resize_to', 96)
    
    # Create transforms with resize
    # For fine-tuning: use Imagebits normalization
    # For training from scratch: use Land Patches normalization
    augment = config.get('augmentation', True)
    is_finetune = config.get('pretrained_checkpoint') is not None
    train_transform = get_transforms(
        dataset='land_patches', 
        augment=augment, 
        resize=(resize_to, resize_to),
        use_imagebits_norm=is_finetune
    )
    test_transform = get_transforms(
        dataset='land_patches', 
        augment=False, 
        resize=(resize_to, resize_to),
        use_imagebits_norm=is_finetune
    )
    
    if is_finetune:
        print("Using Imagebits normalization (for fine-tuning)")
    else:
        print("Using Land Patches normalization (training from scratch)")
    
    # Create datasets (Land Patches has train/val/test splits)
    train_dataset = LandPatchesDataset(data_path, split='train', transform=train_transform)
    val_dataset = LandPatchesDataset(data_path, split='val', transform=test_transform)
    test_dataset = LandPatchesDataset(data_path, split='test', transform=test_transform)
    
    print(f"Images resized to: {resize_to}x{resize_to}")
    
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
    test_loader = DataLoader(
        test_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=NUM_WORKERS,
        pin_memory=True
    )
    
    # Create model
    model = create_model(config)
    print(f"Model: {config['model']} ({count_parameters(model):,} parameters)")
    
    # Load pre-trained weights if available
    pretrained_checkpoint = config.get('pretrained_checkpoint')
    if pretrained_checkpoint:
        pretrained_path = checkpoint_dir / pretrained_checkpoint
        if pretrained_path.exists():
            freeze_backbone = config.get('freeze_backbone', False)
            load_pretrained_weights(model, pretrained_path, device, freeze_backbone)
        else:
            print(f"WARNING: Pre-trained checkpoint not found at {pretrained_path}")
            print("Training from scratch instead!")
    
    # Create trainer and train
    trainer = Trainer(model, device, checkpoint_dir=checkpoint_dir)
    history, best_val_acc = trainer.train(train_loader, val_loader, config)
    
    # Final evaluation on test set
    print(f"\nFinal Test Set Evaluation:")
    trainer.load_checkpoint(checkpoint_dir / f"{config['name']}_best.pth")
    test_loss, test_acc, test_f1, _, _ = trainer.evaluate(test_loader)
    print(f"  Test Accuracy: {test_acc:.2f}%")
    print(f"  Test F1 Score: {test_f1:.4f}")
    
    # Save test results to history file
    trainer.save_test_metrics(test_acc, test_f1, config['name'])
    
    return history, best_val_acc, test_acc


def main():
    parser = argparse.ArgumentParser(
        description='Fine-tune models from Imagebits to Land Patches',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__
    )
    parser.add_argument('-e', '--experiment', nargs='+',
                        help='Experiment name(s) to run')
    parser.add_argument('--list', action='store_true',
                        help='List all available fine-tuning experiments')
    parser.add_argument('--all', action='store_true',
                        help='Run all fine-tuning experiments')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Override number of epochs')
    parser.add_argument('--lr', type=float, default=None,
                        help='Override learning rate')
    parser.add_argument('--data-path', type=str, default='land_patches',
                        help='Path to Land Patches dataset')
    parser.add_argument('--checkpoint-dir', type=str, default='checkpoints',
                        help='Directory for checkpoints')
    parser.add_argument('--seed', type=int, default=42,
                        help='Random seed')
    parser.add_argument('--device', type=str, default=None,
                        help='Device (cuda/cpu)')
    
    args = parser.parse_args()
    
    # List experiments and exit
    if args.list:
        list_finetune_experiments()
        return
    
    # Determine experiments to run
    if args.all:
        experiments = list(FINETUNE_EXPERIMENTS.keys())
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
    
    # Handle paths
    script_dir = Path(__file__).parent.parent
    data_path = script_dir / args.data_path
    checkpoint_dir = script_dir / args.checkpoint_dir
    
    # Run experiments
    results = {}
    for exp_name in experiments:
        try:
            history, val_acc, test_acc = finetune_experiment(
                exp_name,
                data_path,
                checkpoint_dir,
                device,
                overrides
            )
            results[exp_name] = {'val_acc': val_acc, 'test_acc': test_acc}
        except Exception as e:
            print(f"Error in {exp_name}: {e}")
            import traceback
            traceback.print_exc()
            results[exp_name] = None
    
    # Print summary
    print("\n" + "=" * 70)
    print("FINE-TUNING SUMMARY")
    print("=" * 70)
    print(f"{'Experiment':<40} {'Val Acc':>12} {'Test Acc':>12}")
    print("-" * 70)
    for exp_name, res in results.items():
        if res is not None:
            print(f"  {exp_name:<38} {res['val_acc']:>10.2f}% {res['test_acc']:>10.2f}%")
        else:
            print(f"  {exp_name:<38} {'FAILED':>12} {'FAILED':>12}")
    print("=" * 70)


if __name__ == '__main__':
    main()
