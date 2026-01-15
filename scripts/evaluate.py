#!/usr/bin/env python3
"""
Evaluation script for trained models.

Usage:
    # Evaluate all models for a dataset
    python scripts/evaluate.py --dataset imagebits --results_dir results/imagebits
    
    # Generate specific plots
    python scripts/evaluate.py --dataset imagebits --plots training_curves augmentation confusion
    
    # Evaluate fine-tuning comparison
    python scripts/evaluate.py --dataset land_patches --finetune_comparison
"""

import argparse
import json
import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
import numpy as np
from torch.utils.data import DataLoader

from src.evaluation.plots import (
    plot_training_curves,
    plot_multiple_training_curves,
    plot_augmentation_comparison,
    plot_augmentation_comparison_multi,
    plot_model_comparison_grid,
    plot_confusion_matrix,
    plot_confusion_matrices_grid,
    plot_class_level_accuracy,
    plot_finetune_vs_scratch,
    plot_finetune_vs_scratch_multi
)
from src.evaluation.metrics import (
    get_predictions,
    compute_class_accuracy,
    compute_metrics_from_history,
    load_model_and_evaluate,
    load_history,
    find_histories
)
from src.evaluation.tables import (
    create_comparison_table,
    create_augmentation_table,
    create_finetune_table,
    create_class_accuracy_table,
    print_comparison_summary,
    print_augmentation_summary
)

from src.data.datasets import ImagebitsDataset, LandPatchesDataset
from src.data.transforms import get_test_transforms
from src.models.mlp import MLP
from src.models.deepconvnet import DeepConvNet, EmptyNorm
from src.models.seresnet import CustomSEResNet, SEBasicBlock
from src.models.densenet import CustomDenseNet

import torch.nn as nn


# =============================================================================
# Configuration
# =============================================================================

# Dataset configurations
DATASET_CONFIG = {
    'imagebits': {
        'num_classes': 10,
        'img_size': 96,
        'class_names': ['airplane', 'bird', 'car', 'cat', 'deer', 
                       'dog', 'horse', 'monkey', 'ship', 'truck'],
        'input_size': 3 * 96 * 96
    },
    'land_patches': {
        'num_classes': 10,
        'img_size': 64,
        'class_names': ['AnnualCrop', 'Forest', 'HerbaceousVegetation', 
                       'Highway', 'Industrial', 'Pasture', 'PermanentCrop', 
                       'Residential', 'River', 'SeaLake'],
        'input_size': 3 * 64 * 64
    }
}

# Model configurations for loading
MODEL_CONFIG = {
    'mlp': {
        'class': MLP,
        'kwargs_imagebits': {'num_classes': 10, 'input_size': 3*96*96, 'hidden_sizes': [512, 256], 'dropout': 0.5},
        'kwargs_land_patches': {'num_classes': 10, 'input_size': 3*64*64, 'hidden_sizes': [512, 256], 'dropout': 0.5}
    },
    'deepconvnet_bn': {
        'class': DeepConvNet,
        'kwargs_imagebits': {'norm_layer': nn.BatchNorm2d, 'num_classes': 10},
        'kwargs_land_patches': {'norm_layer': nn.BatchNorm2d, 'num_classes': 10}
    },
    'deepconvnet_no_bn': {
        'class': DeepConvNet,
        'kwargs_imagebits': {'norm_layer': EmptyNorm, 'num_classes': 10},
        'kwargs_land_patches': {'norm_layer': EmptyNorm, 'num_classes': 10}
    },
    'seresnet': {
        'class': CustomSEResNet,
        'kwargs_imagebits': {'block': SEBasicBlock, 'layers': [2, 2, 2, 2], 'num_classes': 10},
        'kwargs_land_patches': {'block': SEBasicBlock, 'layers': [2, 2, 2, 2], 'num_classes': 10}
    },
    'densenet': {
        'class': CustomDenseNet,
        'kwargs_imagebits': {'growth_rate': 12, 'block_config': (4, 6, 8), 'num_classes': 10},
        'kwargs_land_patches': {'growth_rate': 12, 'block_config': (4, 6, 8), 'num_classes': 10}
    }
}


def create_dataloader(dataset_name: str, data_path: Path, batch_size: int = 64, num_workers: int = 4, img_size: int = None):
    """Create test dataloader for a dataset.
    
    Args:
        dataset_name: Name of dataset
        data_path: Path to dataset
        batch_size: Batch size
        num_workers: Number of workers
        img_size: Image size override (for resized experiments)
    """
    config = DATASET_CONFIG[dataset_name]
    actual_img_size = img_size if img_size else config['img_size']
    test_transform = get_test_transforms(actual_img_size)
    
    if dataset_name == 'imagebits':
        test_dataset = ImagebitsDataset(data_path, 'test', transform=test_transform)
    else:
        test_dataset = LandPatchesDataset(data_path, 'test', transform=test_transform)
    
    return DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def get_img_size_from_exp_name(exp_name: str, dataset: str) -> int:
    """Detect image size from experiment name.
    
    Returns 96 for finetune/scratch experiments (unless _64 suffix), else native size.
    """
    if dataset == 'land_patches':
        # Check if explicitly 64
        if '_64' in exp_name:
            return 64
        # Finetune and scratch experiments use 96 by default
        if 'finetune' in exp_name or 'scratch' in exp_name:
            return 96
    return DATASET_CONFIG[dataset]['img_size']


def get_model_type_from_exp_name(exp_name: str) -> str:
    """
    Extract model type from experiment name.
    
    Examples:
        'deepconvnet_bn_scratch_64_land_patches' -> 'deepconvnet_bn'
        'seresnet_finetune_land_patches' -> 'seresnet'
        'mlp_aug_imagebits' -> 'mlp'
    """
    # Check against known model types (longer matches first to avoid partial matches)
    model_types_sorted = sorted(MODEL_CONFIG.keys(), key=len, reverse=True)
    for model_type in model_types_sorted:
        if model_type in exp_name:
            return model_type
    return None


def load_model(model_type: str, checkpoint_path: str, dataset: str, device: torch.device, exp_name: str = None):
    """Load a model from checkpoint.
    
    Args:
        model_type: Type of model (e.g., 'mlp', 'deepconvnet_bn')
        checkpoint_path: Path to checkpoint file
        dataset: Dataset name
        device: Device to load model on
        exp_name: Experiment name (used to detect resize for MLP)
    """
    config = MODEL_CONFIG[model_type]
    kwargs_key = f'kwargs_{dataset}'
    kwargs = config[kwargs_key].copy()
    
    # For MLP, detect if this is a resized experiment (96x96 instead of native 64x64)
    # This handles finetune/scratch experiments that use resize_to: 96
    if model_type == 'mlp' and exp_name:
        # Experiments with _96 suffix or finetune/scratch (without _64) use 96x96
        uses_96 = ('_96' in exp_name or 
                   ('finetune' in exp_name and '_64' not in exp_name) or
                   ('scratch' in exp_name and '_64' not in exp_name))
        if uses_96 and dataset == 'land_patches':
            kwargs['input_size'] = 3 * 96 * 96
    
    model = config['class'](**kwargs)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    return model


# =============================================================================
# Main Evaluation Functions
# =============================================================================

def evaluate_training_curves(histories: dict, results_dir: Path, dataset: str):
    """Plot training curves for all models.
    
    Args:
        histories: Dict mapping exp names to history dicts
    """
    print("\n" + "=" * 60)
    print("1. PLOTTING TRAINING CURVES")
    print("=" * 60)
    
    save_dir = results_dir / 'training_curves'
    save_dir.mkdir(parents=True, exist_ok=True)
    
    # Plot individual curves
    plot_multiple_training_curves(histories, save_dir=save_dir)
    print(f"Saved individual training curves to {save_dir}")


def evaluate_augmentation_comparison(histories: dict, results_dir: Path, dataset: str):
    """Plot augmentation comparison.
    
    Args:
        histories: Dict mapping exp names to history dicts
    """
    print("\n" + "=" * 60)
    print("2. AUGMENTATION COMPARISON")
    print("=" * 60)
    
    # Find aug/no_aug pairs
    aug_pairs = {}
    aug_histories = {}
    no_aug_histories = {}
    
    for name, hist in histories.items():
        if '_aug' in name and '_no_aug' not in name:
            # Extract base model name (e.g., 'mlp' from 'mlp_aug_imagebits')
            base_name = name.replace('_aug', '').replace(f'_{dataset}', '')
            no_aug_name_pattern = f"{base_name}_no_aug"
            
            # Find matching no_aug experiment
            for other_name, other_hist in histories.items():
                if no_aug_name_pattern in other_name:
                    aug_pairs[base_name] = (hist, other_hist)
                    aug_histories[base_name] = hist
                    no_aug_histories[base_name] = other_hist
                    break
    
    if aug_pairs:
        # Plot multi-model comparison
        save_path = results_dir / f'{dataset}_augmentation_comparison.png'
        plot_augmentation_comparison_multi(aug_pairs, save_path=save_path)
        
        # Print summary
        print_augmentation_summary(aug_histories, no_aug_histories)
        
        # Save table
        table = create_augmentation_table(
            aug_histories, no_aug_histories, 
            save_path=results_dir / f'{dataset}_augmentation_table.csv'
        )
        print(table)
    else:
        print("No augmentation comparison pairs found in histories.")


def evaluate_comparison_table(histories: dict, results_dir: Path, dataset: str):
    """Create results comparison table.
    
    Args:
        histories: Dict mapping exp names to history dicts
    """
    print("\n" + "=" * 60)
    print("3. RESULTS COMPARISON TABLE")
    print("=" * 60)
    # Filter out no_batch models and use short names
    filtered_histories = {}
    for name, hist in histories.items():
        if 'no_bn' in name.lower():
            continue
        # Strip dataset suffix for display
        short_name = name
        short_name = short_name.replace(f'_{dataset}', '')
        filtered_histories[short_name] = hist

    table = create_comparison_table(
        filtered_histories, 
        save_path=results_dir / f'{dataset}_comparison.csv',
        include_test=True,
    )
    print_comparison_summary(table, f"Results Comparison - {dataset.upper()}")


def evaluate_model_comparison_grid(histories: dict, results_dir: Path, dataset: str):
    """Create 4-panel model comparison grid.
    
    Args:
        histories: Dict mapping exp names to history dicts
    """
    print("\n" + "=" * 60)
    print("4. MODEL COMPARISON GRID (4-panel plot)")
    print("=" * 60)
    
    # Filter out no_batch models and use short names
    filtered_histories = {}
    for name, hist in histories.items():
        if 'no_bn' in name.lower():
            continue
        # Strip dataset suffix for display
        short_name = name
        short_name = short_name.replace(f'_{dataset}', '')
        filtered_histories[short_name] = hist
    
    save_path = results_dir / f'{dataset}_model_comparison_grid.png'
    plot_model_comparison_grid(filtered_histories, save_path=save_path)


def evaluate_confusion_matrices(
    checkpoints_dir: Path, 
    data_path: Path, 
    results_dir: Path, 
    dataset: str,
    device: torch.device,
    histories: dict = None
):
    """Generate confusion matrices for best models.
    
    Args:
        histories: Dict mapping exp names to history dicts. Used to discover all experiments.
    """
    print("\n" + "=" * 60)
    print("5. CONFUSION MATRICES")
    print("=" * 60)
    
    config = DATASET_CONFIG[dataset]
    
    predictions = {}
    # Cache dataloaders by image size to avoid recreating
    dataloaders_cache = {}
    
    # Use histories to discover all experiments
    if histories:
        for exp_name in histories.keys():
            # Skip no_bn models
            if 'no_bn' in exp_name.lower():
                continue
            
            # Get model type for loading
            model_type = get_model_type_from_exp_name(exp_name)
            if not model_type:
                print(f"  Could not determine model type for {exp_name}")
                continue
            
            # Find checkpoint using experiment name
            checkpoint_pattern = f"{exp_name}_best.pth"
            matches = list(checkpoints_dir.glob(checkpoint_pattern))
            
            if not matches:
                # Try without dataset suffix
                checkpoint_pattern = f"{exp_name.replace(f'_{dataset}', '')}_best.pth"
                matches = list(checkpoints_dir.glob(f"*{checkpoint_pattern}"))
            
            if matches:
                checkpoint_path = matches[0]
                # Use short name for display
                display_name = exp_name.replace(f'_{dataset}', '')
                print(f"Loading {display_name} from {checkpoint_path.name}")
                try:
                    # Get correct image size for this experiment
                    img_size = get_img_size_from_exp_name(exp_name, dataset)
                    if img_size not in dataloaders_cache:
                        dataloaders_cache[img_size] = create_dataloader(dataset, data_path, img_size=img_size)
                    test_loader = dataloaders_cache[img_size]
                    
                    model = load_model(model_type, str(checkpoint_path), dataset, device, exp_name)
                    y_true, y_pred = get_predictions(model, test_loader, device)
                    predictions[display_name] = (y_true, y_pred)
                except Exception as e:
                    print(f"  Error loading {display_name}: {e}")
            else:
                print(f"  No checkpoint found for {exp_name}")
    else:
        print("  No histories provided - skipping confusion matrices")
    
    if predictions:
        save_path = results_dir / f'{dataset}_confusion_matrices.png'
        plot_confusion_matrices_grid(predictions, config['class_names'], save_path=save_path)
    else:
        print("No model checkpoints found for confusion matrix generation.")


def evaluate_class_accuracy(
    checkpoints_dir: Path, 
    data_path: Path, 
    results_dir: Path, 
    dataset: str,
    device: torch.device,
    histories: dict = None
):
    """Analyze class-level accuracy.
    
    Args:
        histories: Dict mapping exp names to history dicts. Used to discover all experiments.
    """
    print("\n" + "=" * 60)
    print("6. CLASS-LEVEL ACCURACY ANALYSIS")
    print("=" * 60)
    
    config = DATASET_CONFIG[dataset]
    
    class_accuracies = {}
    # Cache dataloaders by image size to avoid recreating
    dataloaders_cache = {}
    
    # Use histories to discover all experiments
    if histories:
        for exp_name in histories.keys():
            # Skip no_bn models
            if 'no_bn' in exp_name.lower():
                continue
            
            # Get model type for loading
            model_type = get_model_type_from_exp_name(exp_name)
            if not model_type:
                print(f"  Could not determine model type for {exp_name}")
                continue
            
            # Find checkpoint using experiment name
            checkpoint_pattern = f"{exp_name}_best.pth"
            matches = list(checkpoints_dir.glob(checkpoint_pattern))
            
            if not matches:
                # Try without dataset suffix
                checkpoint_pattern = f"{exp_name.replace(f'_{dataset}', '')}_best.pth"
                matches = list(checkpoints_dir.glob(f"*{checkpoint_pattern}"))
            
            if matches:
                checkpoint_path = matches[0]
                # Use short name for display
                display_name = exp_name.replace(f'_{dataset}', '')
                try:
                    # Get correct image size for this experiment
                    img_size = get_img_size_from_exp_name(exp_name, dataset)
                    if img_size not in dataloaders_cache:
                        dataloaders_cache[img_size] = create_dataloader(dataset, data_path, img_size=img_size)
                    test_loader = dataloaders_cache[img_size]
                    
                    model = load_model(model_type, str(checkpoint_path), dataset, device, exp_name)
                    y_true, y_pred = get_predictions(model, test_loader, device)
                    class_accuracies[display_name] = compute_class_accuracy(
                        y_true, y_pred, config['class_names']
                    )
                except Exception as e:
                    print(f"  Error with {display_name}: {e}")
            else:
                print(f"  No checkpoint found for {exp_name}")
    else:
        print("  No histories provided - skipping class accuracy")
    
    if class_accuracies:
        # Plot
        save_path = results_dir / f'{dataset}_class_accuracy.png'
        plot_class_level_accuracy(class_accuracies, config['class_names'], save_path=save_path)
        
        # Table
        table = create_class_accuracy_table(
            class_accuracies, config['class_names'],
            save_path=results_dir / f'{dataset}_class_accuracy.csv'
        )
        print(table)
    else:
        print("No models found for class-level accuracy analysis.")


def evaluate_finetune_comparison(
    checkpoints_dir: Path, 
    results_dir: Path, 
    target_dataset: str = 'land_patches'
):
    """Compare fine-tuning vs training from scratch."""
    print("\n" + "=" * 60)
    print("7. FINE-TUNING VS TRAINING FROM SCRATCH")
    print("=" * 60)
    
    # Find finetune and scratch histories
    finetune_histories = {}
    scratch_histories = {}
    
    for hist_file in checkpoints_dir.glob(f"*{target_dataset}*_history.json"):
        name = hist_file.stem.replace(f'_{target_dataset}', '').replace('_history', '')
        history = load_history(str(hist_file))
        
        if 'finetune' in name.lower():
            finetune_histories[name] = history
        elif 'scratch' in name.lower():
            scratch_histories[name] = history
    
    if not finetune_histories or not scratch_histories:
        print("No fine-tuning comparison data found.")
        print(f"  Fine-tune experiments: {len(finetune_histories)}")
        print(f"  Scratch experiments: {len(scratch_histories)}")
        return
    
    # Match pairs for plotting
    comparisons = {}
    for ft_name, ft_hist in finetune_histories.items():
        # Find matching scratch model
        base_name = ft_name.replace('_finetune', '').replace('_frozen', '')
        scratch_name = f"{base_name}_scratch"
        
        for sc_name, sc_hist in scratch_histories.items():
            if base_name in sc_name:
                comparisons[base_name] = (ft_hist, sc_hist)
                break
    
    if comparisons:
        # Plot
        save_path = results_dir / f'{target_dataset}_finetune_vs_scratch.png'
        plot_finetune_vs_scratch_multi(comparisons, save_path=save_path)
        
        # Table
        table = create_finetune_table(
            finetune_histories, scratch_histories,
            save_path=results_dir / f'{target_dataset}_finetune_table.csv'
        )
        print(table)
    else:
        print("Could not match fine-tune and scratch histories.")


def main():
    parser = argparse.ArgumentParser(description='Evaluate trained models')
    parser.add_argument('--dataset', type=str, required=True,
                       choices=['imagebits', 'land_patches'],
                       help='Dataset to evaluate')
    parser.add_argument('--checkpoints_dir', type=str, default='checkpoints',
                       help='Directory containing model checkpoints and histories')
    parser.add_argument('--data_dir', type=str, default=None,
                       help='Directory containing datasets')
    parser.add_argument('--results_dir', type=str, default='results',
                       help='Directory to save results')
    parser.add_argument('--plots', nargs='+', 
                       choices=['training_curves', 'augmentation', 'comparison', 
                               'grid', 'confusion', 'class_accuracy', 'finetune'],
                       default=['training_curves', 'augmentation', 'comparison', 
                               'grid', 'confusion', 'class_accuracy'],
                       help='Which plots to generate')
    parser.add_argument('--finetune_comparison', action='store_true',
                       help='Include fine-tuning comparison (for land_patches)')
    parser.add_argument('--device', type=str, default='cuda',
                       help='Device to use (cuda/cpu)')
    
    args = parser.parse_args()
    
    # Setup paths
    base_path = Path(__file__).parent.parent
    checkpoints_dir = base_path / args.checkpoints_dir
    results_dir = base_path / args.results_dir / args.dataset
    results_dir.mkdir(parents=True, exist_ok=True)
    
    if args.data_dir:
        data_path = Path(args.data_dir) / args.dataset
    else:
        data_path = base_path / args.dataset
    
    device = torch.device(args.device if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load all histories
    print(f"\nSearching for histories in {checkpoints_dir}...")
    histories = find_histories(str(checkpoints_dir), args.dataset)
    print(f"Found {len(histories)} experiment(s): {list(histories.keys())}")
    
    if not histories:
        print(f"No history files found for {args.dataset}!")
        print("Make sure you have trained models and saved their histories.")
        return
    
    # Show test metrics summary if available
    print("\nTest metrics from histories:")
    for name, hist in histories.items():
        if hist.get('test_acc'):
            test_f1 = hist.get('test_f1')
            f1_str = f"{test_f1:.4f}" if test_f1 else 'N/A'
            print(f"  {name}: Test Acc={hist['test_acc']:.2f}%, Test F1={f1_str}")
        else:
            print(f"  {name}: No test metrics (run training to completion)")
    
    # Run evaluations
    if 'training_curves' in args.plots:
        evaluate_training_curves(histories, results_dir, args.dataset)
    
    if 'augmentation' in args.plots:
        evaluate_augmentation_comparison(histories, results_dir, args.dataset)
    
    if 'comparison' in args.plots:
        evaluate_comparison_table(histories, results_dir, args.dataset)
    
    if 'grid' in args.plots:
        evaluate_model_comparison_grid(histories, results_dir, args.dataset)
    
    if 'confusion' in args.plots:
        evaluate_confusion_matrices(checkpoints_dir, data_path, results_dir, 
                                    args.dataset, device, histories)
    
    if 'class_accuracy' in args.plots:
        evaluate_class_accuracy(checkpoints_dir, data_path, results_dir, 
                               args.dataset, device, histories)
    
    if args.finetune_comparison or 'finetune' in args.plots:
        evaluate_finetune_comparison(checkpoints_dir, results_dir, args.dataset)
    
    print("\n" + "=" * 60)
    print("EVALUATION COMPLETE")
    print("=" * 60)
    print(f"Results saved to: {results_dir}")


if __name__ == '__main__':
    main()
