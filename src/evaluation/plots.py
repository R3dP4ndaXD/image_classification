"""
Plotting functions for model evaluation and comparison.
"""

import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Any
from sklearn.metrics import confusion_matrix
import json


def load_history(history_path: str) -> Dict:
    """Load training history from JSON file."""
    with open(history_path, 'r') as f:
        return json.load(f)


# =============================================================================
# 1. Training Curves for Individual Models
# =============================================================================

def plot_training_curves(
    history: Dict,
    title: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 4)
) -> plt.Figure:
    """
    Plot training curves (loss, accuracy, F1) for a single model.
    
    Args:
        history: Dictionary containing training history with keys:
                 'train_loss', 'val_loss', 'train_acc', 'val_acc', 
                 'train_f1', 'val_f1'
        title: Title for the plot
        save_path: Optional path to save the figure
        figsize: Figure size
        
    Returns:
        matplotlib Figure object
    """
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Determine if we have validation or test metrics
    val_key = 'val_loss' if 'val_loss' in history else 'test_loss'
    val_acc_key = 'val_acc' if 'val_acc' in history else 'test_acc'
    val_f1_key = 'val_f1' if 'val_f1' in history else 'test_f1'
    
    val_label = 'Validation' if 'val_loss' in history else 'Test'
    
    # Loss curves
    axes[0].plot(history['train_loss'], label='Train Loss', color='blue', linewidth=2)
    if val_key in history:
        axes[0].plot(history[val_key], label=f'{val_label} Loss', color='red', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=11)
    axes[0].set_ylabel('Loss', fontsize=11)
    axes[0].set_title(f'{title} - Loss Curves', fontsize=12)
    axes[0].legend(fontsize=10)
    axes[0].grid(True, alpha=0.3)
    
    # Accuracy curves
    axes[1].plot(history['train_acc'], label='Train Accuracy', color='blue', linewidth=2)
    if val_acc_key in history:
        axes[1].plot(history[val_acc_key], label=f'{val_label} Accuracy', color='red', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=11)
    axes[1].set_ylabel('Accuracy (%)', fontsize=11)
    axes[1].set_title(f'{title} - Accuracy Curves', fontsize=12)
    axes[1].legend(fontsize=10)
    axes[1].grid(True, alpha=0.3)
    
    # F1 curves
    if 'train_f1' in history:
        axes[2].plot(history['train_f1'], label='Train F1', color='blue', linewidth=2)
        if val_f1_key in history:
            axes[2].plot(history[val_f1_key], label=f'{val_label} F1', color='red', linewidth=2)
        axes[2].set_xlabel('Epoch', fontsize=11)
        axes[2].set_ylabel('F1 Score', fontsize=11)
        axes[2].set_title(f'{title} - F1 Score', fontsize=12)
        axes[2].legend(fontsize=10)
        axes[2].grid(True, alpha=0.3)
    else:
        axes[2].text(0.5, 0.5, 'F1 Score\nNot Available', 
                     ha='center', va='center', fontsize=14, transform=axes[2].transAxes)
        axes[2].set_title(f'{title} - F1 Score', fontsize=12)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved training curves to {save_path}")
    
    return fig


def plot_multiple_training_curves(
    histories: Dict[str, Dict],
    save_dir: Optional[str] = None,
    figsize: Tuple[int, int] = (15, 4)
) -> Dict[str, plt.Figure]:
    """
    Plot training curves for multiple models, each in a separate figure.
    
    Args:
        histories: Dictionary mapping model names to their history dicts
        save_dir: Optional directory to save figures
        figsize: Figure size for each plot
        
    Returns:
        Dictionary mapping model names to their Figure objects
    """
    figures = {}
    
    if save_dir:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    for model_name, history in histories.items():
        save_path = None
        if save_dir:
            save_path = save_dir / f'{model_name}_training_curves.png'
        
        fig = plot_training_curves(history, model_name, save_path, figsize)
        figures[model_name] = fig
    
    return figures


# =============================================================================
# 2. Augmentation Comparison Plots
# =============================================================================

def plot_augmentation_comparison(
    history_aug: Dict,
    history_no_aug: Dict,
    model_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
) -> plt.Figure:
    """
    Plot augmentation comparison for a single model (with vs without augmentation).
    
    Args:
        history_aug: History dictionary for model trained WITH augmentation
        history_no_aug: History dictionary for model trained WITHOUT augmentation
        model_name: Name of the model
        save_path: Optional path to save the figure
        figsize: Figure size
        
    Returns:
        matplotlib Figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Determine val/test key
    val_acc_key = 'val_acc' if 'val_acc' in history_aug else 'test_acc'
    val_loss_key = 'val_loss' if 'val_loss' in history_aug else 'test_loss'
    val_label = 'Validation' if 'val_acc' in history_aug else 'Test'
    
    # Accuracy comparison
    axes[0].plot(history_aug[val_acc_key], label='With Augmentation', 
                 color='#2ecc71', linewidth=2)
    axes[0].plot(history_no_aug[val_acc_key], label='Without Augmentation', 
                 color='#e74c3c', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel(f'{val_label} Accuracy (%)', fontsize=12)
    axes[0].set_title(f'{model_name}: Augmentation Impact on {val_label} Accuracy', fontsize=13)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Loss comparison
    axes[1].plot(history_aug[val_loss_key], label='With Augmentation', 
                 color='#2ecc71', linewidth=2)
    axes[1].plot(history_no_aug[val_loss_key], label='Without Augmentation', 
                 color='#e74c3c', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel(f'{val_label} Loss', fontsize=12)
    axes[1].set_title(f'{model_name}: Augmentation Impact on {val_label} Loss', fontsize=13)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved augmentation comparison to {save_path}")
    
    return fig


def plot_augmentation_comparison_multi(
    aug_pairs: Dict[str, Tuple[Dict, Dict]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> plt.Figure:
    """
    Plot augmentation comparison for multiple models in a grid.
    
    Args:
        aug_pairs: Dictionary mapping model names to (history_aug, history_no_aug) tuples
        save_path: Optional path to save the figure
        figsize: Figure size
        
    Returns:
        matplotlib Figure object
    """
    n_models = len(aug_pairs)
    fig, axes = plt.subplots(n_models, 2, figsize=figsize)
    
    if n_models == 1:
        axes = axes.reshape(1, -1)
    
    for i, (model_name, (history_aug, history_no_aug)) in enumerate(aug_pairs.items()):
        # Determine val/test key
        val_acc_key = 'val_acc' if 'val_acc' in history_aug else 'test_acc'
        val_loss_key = 'val_loss' if 'val_loss' in history_aug else 'test_loss'
        val_label = 'Validation' if 'val_acc' in history_aug else 'Test'
        
        # Accuracy comparison
        axes[i, 0].plot(history_aug[val_acc_key], label='With Augmentation', 
                       color='#2ecc71', linewidth=2)
        axes[i, 0].plot(history_no_aug[val_acc_key], label='Without Augmentation', 
                       color='#e74c3c', linewidth=2)
        axes[i, 0].set_xlabel('Epoch', fontsize=11)
        axes[i, 0].set_ylabel(f'{val_label} Accuracy (%)', fontsize=11)
        axes[i, 0].set_title(f'{model_name}: Augmentation Impact on {val_label} Accuracy', fontsize=12)
        axes[i, 0].legend(fontsize=10)
        axes[i, 0].grid(True, alpha=0.3)
        
        # Loss comparison
        axes[i, 1].plot(history_aug[val_loss_key], label='With Augmentation', 
                       color='#2ecc71', linewidth=2)
        axes[i, 1].plot(history_no_aug[val_loss_key], label='Without Augmentation', 
                       color='#e74c3c', linewidth=2)
        axes[i, 1].set_xlabel('Epoch', fontsize=11)
        axes[i, 1].set_ylabel(f'{val_label} Loss', fontsize=11)
        axes[i, 1].set_title(f'{model_name}: Augmentation Impact on {val_label} Loss', fontsize=12)
        axes[i, 1].legend(fontsize=10)
        axes[i, 1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved multi-model augmentation comparison to {save_path}")
    
    return fig


# =============================================================================
# 4. Model Comparison Grid (4-panel plot)
# =============================================================================

def plot_model_comparison_grid(
    histories: Dict[str, Dict],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 10)
) -> plt.Figure:
    """
    Create a 4-panel comparison plot: accuracy, F1, loss, and best accuracy bar chart.
    
    Args:
        histories: Dictionary mapping model names to their history dicts
        save_path: Optional path to save the figure
        figsize: Figure size
        
    Returns:
        matplotlib Figure object
    """
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # Determine val/test keys from first history
    first_history = next(iter(histories.values()))
    val_acc_key = 'val_acc' if 'val_acc' in first_history else 'test_acc'
    val_loss_key = 'val_loss' if 'val_loss' in first_history else 'test_loss'
    val_f1_key = 'val_f1' if 'val_f1' in first_history else 'test_f1'
    val_label = 'Validation' if 'val_acc' in first_history else 'Test'
    
    colors = plt.cm.tab10(np.linspace(0, 1, len(histories)))
    
    # Plot 1: Accuracy comparison
    ax1 = axes[0, 0]
    for (name, history), color in zip(histories.items(), colors):
        if val_acc_key in history:
            ax1.plot(history[val_acc_key], label=name, color=color, linewidth=2)
    ax1.set_xlabel('Epoch', fontsize=11)
    ax1.set_ylabel(f'{val_label} Accuracy (%)', fontsize=11)
    ax1.set_title(f'{val_label} Accuracy Comparison', fontsize=12)
    ax1.legend(fontsize=9)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: F1 comparison
    ax2 = axes[0, 1]
    for (name, history), color in zip(histories.items(), colors):
        if val_f1_key in history:
            ax2.plot(history[val_f1_key], label=name, color=color, linewidth=2)
    ax2.set_xlabel('Epoch', fontsize=11)
    ax2.set_ylabel(f'{val_label} F1 Score', fontsize=11)
    ax2.set_title(f'{val_label} F1 Score Comparison', fontsize=12)
    ax2.legend(fontsize=9)
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: Loss comparison
    ax3 = axes[1, 0]
    for (name, history), color in zip(histories.items(), colors):
        if val_loss_key in history:
            ax3.plot(history[val_loss_key], label=name, color=color, linewidth=2)
    ax3.set_xlabel('Epoch', fontsize=11)
    ax3.set_ylabel(f'{val_label} Loss', fontsize=11)
    ax3.set_title(f'{val_label} Loss Comparison', fontsize=12)
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Bar chart of best test accuracies
    ax4 = axes[1, 1]
    model_names = list(histories.keys())
    # Wrap long names
    display_names = [name.replace('_', '\n') if len(name) > 15 else name for name in model_names]
    test_accs = []
    for history in histories.values():
        if 'test_acc' in history:
            test_accs.append(history['test_acc'])
        else:
            test_accs.append(0)
    
    bars = ax4.bar(range(len(model_names)), test_accs, color=colors)
    ax4.set_xticks(range(len(model_names)))
    ax4.set_xticklabels(display_names, fontsize=9, rotation=45, ha='right')
    ax4.set_ylabel('Test Accuracy (%)', fontsize=11)
    ax4.set_title('Test Accuracy by Model', fontsize=12)
    ax4.set_ylim(0, 100)
    
    # Add value labels on bars
    for bar, acc in zip(bars, test_accs):
        ax4.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{acc:.2f}%', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved model comparison grid to {save_path}")
    
    return fig


# =============================================================================
# 5. Confusion Matrix
# =============================================================================

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str],
    title: str = 'Confusion Matrix',
    ax: Optional[plt.Axes] = None,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (10, 8),
    cmap: str = 'Blues',
    normalize: bool = False
) -> plt.Figure:
    """
    Plot confusion matrix.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        title: Title for the plot
        ax: Optional axes to plot on
        save_path: Optional path to save the figure
        figsize: Figure size (used if ax is None)
        cmap: Colormap name
        normalize: Whether to normalize the confusion matrix
        
    Returns:
        matplotlib Figure object (or None if ax was provided)
    """
    cm = confusion_matrix(y_true, y_pred)
    
    if normalize:
        cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
        fmt = '.2f'
    else:
        fmt = 'd'
    
    fig = None
    if ax is None:
        fig, ax = plt.subplots(figsize=figsize)
    
    im = ax.imshow(cm, interpolation='nearest', cmap=cmap)
    ax.set_title(title, fontsize=13)
    
    # Add colorbar
    cbar = plt.colorbar(im, ax=ax)
    
    # Set ticks
    tick_marks = np.arange(len(class_names))
    ax.set_xticks(tick_marks)
    ax.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
    ax.set_yticks(tick_marks)
    ax.set_yticklabels(class_names, fontsize=9)
    
    # Add text annotations
    thresh = cm.max() / 2.
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], fmt),
                   ha='center', va='center', fontsize=8,
                   color='white' if cm[i, j] > thresh else 'black')
    
    ax.set_xlabel('Predicted', fontsize=11)
    ax.set_ylabel('True', fontsize=11)
    
    if save_path and fig is not None:
        plt.tight_layout()
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved confusion matrix to {save_path}")
    
    return fig


def plot_confusion_matrices_grid(
    predictions: Dict[str, Tuple[np.ndarray, np.ndarray]],
    class_names: List[str],
    save_path: Optional[str] = None,
    figsize: Optional[Tuple[int, int]] = None,
    normalize: bool = False
) -> plt.Figure:
    """
    Plot confusion matrices for multiple models in a grid.
    
    Args:
        predictions: Dictionary mapping model names to (y_true, y_pred) tuples
        class_names: List of class names
        save_path: Optional path to save the figure
        figsize: Figure size
        normalize: Whether to normalize confusion matrices
        
    Returns:
        matplotlib Figure object
    """
    n_models = len(predictions)
    n_cols = min(3, n_models)
    n_rows = (n_models + n_cols - 1) // n_cols
    
    if figsize is None:
        figsize = (7 * n_cols, 6 * n_rows)
    
    fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
    
    if n_models == 1:
        axes = np.array([axes])
    axes = axes.flatten()
    
    for i, (model_name, (y_true, y_pred)) in enumerate(predictions.items()):
        plot_confusion_matrix(y_true, y_pred, class_names, model_name, 
                             ax=axes[i], normalize=normalize)
    
    # Hide empty subplots
    for j in range(i + 1, len(axes)):
        axes[j].axis('off')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved confusion matrices grid to {save_path}")
    
    return fig


# =============================================================================
# 6. Class-Level Accuracy Analysis
# =============================================================================

def plot_class_level_accuracy(
    class_accuracies: Dict[str, Dict[str, float]],
    class_names: List[str],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 6)
) -> plt.Figure:
    """
    Plot class-level accuracy comparison across models.
    
    Args:
        class_accuracies: Dict mapping model names to dict of {class_name: accuracy}
        class_names: List of class names
        save_path: Optional path to save the figure
        figsize: Figure size
        
    Returns:
        matplotlib Figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    n_models = len(class_accuracies)
    n_classes = len(class_names)
    
    # Plot 1: Grouped bar chart
    ax1 = axes[0]
    x = np.arange(n_classes)
    width = 0.8 / n_models
    colors = plt.cm.tab10(np.linspace(0, 1, n_models))
    
    for i, (model_name, accuracies) in enumerate(class_accuracies.items()):
        accs = [accuracies.get(cn, 0) for cn in class_names]
        offset = (i - n_models/2 + 0.5) * width
        bars = ax1.bar(x + offset, accs, width, label=model_name, color=colors[i])
    
    ax1.set_xlabel('Class', fontsize=11)
    ax1.set_ylabel('Accuracy (%)', fontsize=11)
    ax1.set_title('Class-Level Accuracy by Model', fontsize=12)
    ax1.set_xticks(x)
    ax1.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
    ax1.legend(fontsize=9)
    ax1.set_ylim(0, 105)
    ax1.grid(True, alpha=0.3, axis='y')
    
    # Plot 2: Heatmap
    ax2 = axes[1]
    model_names = list(class_accuracies.keys())
    data = np.array([[class_accuracies[m].get(c, 0) for c in class_names] 
                     for m in model_names])
    
    im = ax2.imshow(data, cmap='RdYlGn', aspect='auto', vmin=0, vmax=100)
    ax2.set_xticks(np.arange(n_classes))
    ax2.set_xticklabels(class_names, rotation=45, ha='right', fontsize=9)
    ax2.set_yticks(np.arange(n_models))
    ax2.set_yticklabels(model_names, fontsize=9)
    ax2.set_title('Class-Level Accuracy Heatmap', fontsize=12)
    
    # Add text annotations
    for i in range(n_models):
        for j in range(n_classes):
            ax2.text(j, i, f'{data[i, j]:.1f}', ha='center', va='center', 
                    fontsize=8, color='black')
    
    plt.colorbar(im, ax=ax2, label='Accuracy (%)')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved class-level accuracy plot to {save_path}")
    
    return fig


# =============================================================================
# 7. Fine-tuning vs Training from Scratch
# =============================================================================

def plot_finetune_vs_scratch(
    finetune_history: Dict,
    scratch_history: Dict,
    model_name: str,
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (14, 5)
) -> plt.Figure:
    """
    Compare fine-tuning vs training from scratch.
    
    Args:
        finetune_history: History from fine-tuned model
        scratch_history: History from model trained from scratch
        model_name: Name of the model
        save_path: Optional path to save the figure
        figsize: Figure size
        
    Returns:
        matplotlib Figure object
    """
    fig, axes = plt.subplots(1, 2, figsize=figsize)
    
    # Determine val/test key
    val_acc_key = 'val_acc' if 'val_acc' in finetune_history else 'test_acc'
    val_loss_key = 'val_loss' if 'val_loss' in finetune_history else 'test_loss'
    val_label = 'Validation' if 'val_acc' in finetune_history else 'Test'
    
    # Accuracy comparison
    axes[0].plot(finetune_history[val_acc_key], label='Fine-tuned', 
                 color='#3498db', linewidth=2)
    axes[0].plot(scratch_history[val_acc_key], label='From Scratch', 
                 color='#e67e22', linewidth=2)
    axes[0].set_xlabel('Epoch', fontsize=12)
    axes[0].set_ylabel(f'{val_label} Accuracy (%)', fontsize=12)
    axes[0].set_title(f'{model_name}: Fine-tuning vs From Scratch ({val_label} Accuracy)', fontsize=13)
    axes[0].legend(fontsize=11)
    axes[0].grid(True, alpha=0.3)
    
    # Loss comparison
    axes[1].plot(finetune_history[val_loss_key], label='Fine-tuned', 
                 color='#3498db', linewidth=2)
    axes[1].plot(scratch_history[val_loss_key], label='From Scratch', 
                 color='#e67e22', linewidth=2)
    axes[1].set_xlabel('Epoch', fontsize=12)
    axes[1].set_ylabel(f'{val_label} Loss', fontsize=12)
    axes[1].set_title(f'{model_name}: Fine-tuning vs From Scratch ({val_label} Loss)', fontsize=13)
    axes[1].legend(fontsize=11)
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved fine-tune vs scratch comparison to {save_path}")
    
    return fig


def plot_finetune_vs_scratch_multi(
    comparisons: Dict[str, Tuple[Dict, Dict]],
    save_path: Optional[str] = None,
    figsize: Tuple[int, int] = (18, 10)
) -> plt.Figure:
    """
    Compare fine-tuning vs training from scratch for multiple models.
    
    Args:
        comparisons: Dict mapping model names to (finetune_history, scratch_history) tuples
        save_path: Optional path to save the figure
        figsize: Figure size
        
    Returns:
        matplotlib Figure object
    """
    n_models = len(comparisons)
    fig, axes = plt.subplots(n_models, 3, figsize=figsize)
    
    if n_models == 1:
        axes = axes.reshape(1, -1)
    
    for i, (model_name, (finetune_history, scratch_history)) in enumerate(comparisons.items()):
        # Determine val/test key
        val_acc_key = 'val_acc' if 'val_acc' in finetune_history else 'test_acc'
        val_loss_key = 'val_loss' if 'val_loss' in finetune_history else 'test_loss'
        val_label = 'Validation' if 'val_acc' in finetune_history else 'Test'
        
        # Column 1: Accuracy comparison (curves)
        axes[i, 0].plot(finetune_history[val_acc_key], label='Fine-tuned', 
                       color='#3498db', linewidth=2)
        axes[i, 0].plot(scratch_history[val_acc_key], label='From Scratch', 
                       color='#e67e22', linewidth=2)
        axes[i, 0].set_xlabel('Epoch', fontsize=11)
        axes[i, 0].set_ylabel(f'{val_label} Accuracy (%)', fontsize=11)
        axes[i, 0].set_title(f'{model_name}: {val_label} Accuracy', fontsize=12)
        axes[i, 0].legend(fontsize=10)
        axes[i, 0].grid(True, alpha=0.3)
        
        # Column 2: Loss comparison (curves)
        axes[i, 1].plot(finetune_history[val_loss_key], label='Fine-tuned', 
                       color='#3498db', linewidth=2)
        axes[i, 1].plot(scratch_history[val_loss_key], label='From Scratch', 
                       color='#e67e22', linewidth=2)
        axes[i, 1].set_xlabel('Epoch', fontsize=11)
        axes[i, 1].set_ylabel(f'{val_label} Loss', fontsize=11)
        axes[i, 1].set_title(f'{model_name}: {val_label} Loss', fontsize=12)
        axes[i, 1].legend(fontsize=10)
        axes[i, 1].grid(True, alpha=0.3)
        
        # Column 3: Test accuracy bar comparison
        ft_test_acc = finetune_history.get('test_acc', 0)
        sc_test_acc = scratch_history.get('test_acc', 0)
        
        bar_positions = [0, 1]
        bar_values = [ft_test_acc, sc_test_acc]
        bar_colors = ['#3498db', '#e67e22']
        bar_labels = ['Fine-tuned', 'From Scratch']
        
        bars = axes[i, 2].bar(bar_positions, bar_values, color=bar_colors, width=0.6)
        axes[i, 2].set_xticks(bar_positions)
        axes[i, 2].set_xticklabels(bar_labels, fontsize=10)
        axes[i, 2].set_ylabel('Test Accuracy (%)', fontsize=11)
        axes[i, 2].set_title(f'{model_name}: Test Accuracy Comparison', fontsize=12)
        axes[i, 2].set_ylim(0, 100)
        axes[i, 2].grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar, val in zip(bars, bar_values):
            axes[i, 2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                           f'{val:.2f}%', ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches='tight')
        print(f"Saved multi-model fine-tune vs scratch comparison to {save_path}")
    
    return fig
