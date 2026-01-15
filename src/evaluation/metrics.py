"""
Metrics computation functions for model evaluation.
"""

import torch
import numpy as np
from typing import Dict, List, Tuple, Optional, Any
from sklearn.metrics import f1_score, classification_report, confusion_matrix
import json
from pathlib import Path


def load_history(history_path: str) -> Dict:
    """
    Load training history from JSON file.
    
    History contains:
    - Per-epoch arrays: train_loss, train_acc, train_f1, val_loss, val_acc, val_f1, lr
    - Summary scalars: best_val_acc, test_acc, test_f1
    """
    with open(history_path, 'r') as f:
        return json.load(f)


def find_histories(checkpoints_dir: str, dataset: str) -> Dict[str, Dict]:
    """
    Find all history files for a dataset.
    
    Args:
        checkpoints_dir: Directory containing checkpoint files
        dataset: Dataset name to filter by
        
    Returns:
        Dictionary mapping experiment names to history dicts
    """
    checkpoints_dir = Path(checkpoints_dir)
    results = {}
    
    for hist_file in checkpoints_dir.glob(f"*{dataset}*_history.json"):
        exp_name = hist_file.stem.replace('_history', '')
        results[exp_name] = load_history(str(hist_file))
    
    return results


def get_predictions(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device
) -> Tuple[np.ndarray, np.ndarray]:
    """
    Get predictions from a model on a data loader.
    
    Args:
        model: PyTorch model
        data_loader: DataLoader to evaluate on
        device: Device to run on
        
    Returns:
        Tuple of (true_labels, predictions)
    """
    model.eval()
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images = images.to(device)
            outputs = model(images)
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.numpy())
    
    return np.array(all_labels), np.array(all_preds)


def compute_class_accuracy(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: List[str]
) -> Dict[str, float]:
    """
    Compute per-class accuracy.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: List of class names
        
    Returns:
        Dictionary mapping class names to their accuracy
    """
    cm = confusion_matrix(y_true, y_pred)
    
    # Per-class accuracy (correct predictions / total samples per class)
    class_acc = {}
    for i, class_name in enumerate(class_names):
        if cm[i].sum() > 0:
            class_acc[class_name] = 100.0 * cm[i, i] / cm[i].sum()
        else:
            class_acc[class_name] = 0.0
    
    return class_acc


def compute_metrics_from_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Compute comprehensive metrics from predictions.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        class_names: Optional list of class names
        
    Returns:
        Dictionary containing various metrics
    """
    accuracy = 100.0 * np.mean(y_true == y_pred)
    f1_weighted = f1_score(y_true, y_pred, average='weighted')
    f1_macro = f1_score(y_true, y_pred, average='macro')
    
    metrics = {
        'accuracy': accuracy,
        'f1_weighted': f1_weighted,
        'f1_macro': f1_macro
    }
    
    if class_names:
        metrics['class_accuracy'] = compute_class_accuracy(y_true, y_pred, class_names)
        metrics['classification_report'] = classification_report(
            y_true, y_pred, target_names=class_names, output_dict=True
        )
    
    return metrics


def compute_metrics_from_history(history: Dict) -> Dict[str, float]:
    """
    Extract final metrics from a training history dictionary.
    
    History now contains both per-epoch arrays and summary scalars:
    - Arrays: train_loss, train_acc, train_f1, val_loss, val_acc, val_f1, lr
    - Scalars: best_val_acc, test_acc, test_f1
    
    Args:
        history: Training history dictionary
        
    Returns:
        Dictionary with summary metrics
    """
    metrics = {
        'final_train_loss': history['train_loss'][-1] if 'train_loss' in history else None,
        'final_train_acc': history['train_acc'][-1] if 'train_acc' in history else None,
        'final_val_loss': history['val_loss'][-1] if 'val_loss' in history else None,
        'final_val_acc': history['val_acc'][-1] if 'val_acc' in history else None,
    }
    
    # Best validation accuracy (scalar in history or computed from array)
    if 'best_val_acc' in history:
        metrics['best_val_acc'] = history['best_val_acc']
    elif 'val_acc' in history:
        metrics['best_val_acc'] = max(history['val_acc'])
    
    # F1 scores
    if 'train_f1' in history:
        metrics['final_train_f1'] = history['train_f1'][-1]
    if 'val_f1' in history:
        metrics['final_val_f1'] = history['val_f1'][-1]
    
    # Test metrics (scalars in history)
    if 'test_acc' in history:
        metrics['test_acc'] = history['test_acc']
    if 'test_f1' in history:
        metrics['test_f1'] = history['test_f1']
    
    return metrics


def evaluate_model(
    model: torch.nn.Module,
    data_loader: torch.utils.data.DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Comprehensive model evaluation.
    
    Args:
        model: PyTorch model
        data_loader: DataLoader to evaluate on
        criterion: Loss function
        device: Device to run on
        class_names: Optional list of class names
        
    Returns:
        Dictionary containing all evaluation metrics
    """
    model.eval()
    running_loss = 0.0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for images, labels in data_loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            
            running_loss += loss.item()
            _, preds = torch.max(outputs, 1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    y_true = np.array(all_labels)
    y_pred = np.array(all_preds)
    
    # Compute metrics
    metrics = compute_metrics_from_predictions(y_true, y_pred, class_names)
    metrics['loss'] = running_loss / len(data_loader)
    metrics['predictions'] = y_pred
    metrics['true_labels'] = y_true
    
    return metrics


def load_model_and_evaluate(
    model_class,
    model_kwargs: Dict,
    checkpoint_path: str,
    data_loader: torch.utils.data.DataLoader,
    device: torch.device,
    class_names: Optional[List[str]] = None
) -> Dict[str, Any]:
    """
    Load a model checkpoint and evaluate it.
    
    Args:
        model_class: Model class to instantiate
        model_kwargs: Keyword arguments for model initialization
        checkpoint_path: Path to model checkpoint
        data_loader: DataLoader to evaluate on
        device: Device to run on
        class_names: Optional list of class names
        
    Returns:
        Dictionary containing evaluation metrics
    """
    # Create model
    model = model_class(**model_kwargs)
    model.load_state_dict(torch.load(checkpoint_path, map_location=device))
    model = model.to(device)
    model.eval()
    
    # Evaluate
    criterion = torch.nn.CrossEntropyLoss()
    metrics = evaluate_model(model, data_loader, criterion, device, class_names)
    
    return metrics


def compare_model_metrics(
    metrics_dict: Dict[str, Dict[str, float]]
) -> Dict[str, Dict[str, float]]:
    """
    Compare metrics across multiple models.
    
    Args:
        metrics_dict: Dictionary mapping model names to their metrics
        
    Returns:
        Comparison dictionary with rankings
    """
    comparison = {}
    
    # Get all metric keys (assuming all models have same metrics)
    metric_keys = ['final_val_acc', 'best_val_acc', 'final_val_f1', 'final_val_loss']
    
    for key in metric_keys:
        values = {name: m.get(key, None) for name, m in metrics_dict.items()}
        values = {k: v for k, v in values.items() if v is not None}
        
        if values:
            # Sort (descending for acc/f1, ascending for loss)
            reverse = key != 'final_val_loss'
            sorted_models = sorted(values.items(), key=lambda x: x[1], reverse=reverse)
            comparison[key] = {name: rank + 1 for rank, (name, _) in enumerate(sorted_models)}
    
    return comparison
