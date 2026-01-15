"""
Table generation functions for results comparison.
"""

import pandas as pd
from typing import Dict, List, Optional, Any
from pathlib import Path
import json


def load_history(history_path: str) -> Dict:
    """Load training history from JSON file."""
    with open(history_path, 'r') as f:
        return json.load(f)


def create_comparison_table(
    histories: Dict[str, Dict],
    save_path: Optional[str] = None,
    include_test: bool = True
) -> pd.DataFrame:
    """
    Create a comparison table from training histories.
    
    History contains per-epoch arrays and summary scalars (best_val_acc, test_acc, test_f1).
    
    Args:
        histories: Dict mapping model names to history dicts
        save_path: Optional path to save the CSV
        include_test: Whether to include test metrics
        
    Returns:
        pandas DataFrame with comparison results
    """
    rows = []
    
    for model_name, history in histories.items():
        row = {
            'Model': model_name,
            'Best Val Acc': history.get('best_val_acc') or (max(history['val_acc']) if 'val_acc' in history else None),
            'Final Train Acc': history['train_acc'][-1] if 'train_acc' in history else None,
            'Final Val Acc': history['val_acc'][-1] if 'val_acc' in history else None,
            'Final Train Loss': history['train_loss'][-1] if 'train_loss' in history else None,
            'Final Val Loss': history['val_loss'][-1] if 'val_loss' in history else None,
        }
        
        # Add F1 scores from history
        if 'train_f1' in history:
            row['Final Train F1'] = history['train_f1'][-1]
        if 'val_f1' in history:
            row['Final Val F1'] = history['val_f1'][-1]
        
        # Add test metrics
        if include_test:
            if 'test_acc' in history:
                row['Test Acc'] = history['test_acc']
            if 'test_f1' in history:
                row['Test F1'] = history['test_f1']
        
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Round numeric columns
    numeric_cols = df.select_dtypes(include=['float64', 'float32']).columns
    for col in numeric_cols:
        if 'Acc' in col or 'F1' in col:
            df[col] = df[col].round(2)
        else:
            df[col] = df[col].round(4)
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved comparison table to {save_path}")
    
    return df


def create_augmentation_table(
    aug_histories: Dict[str, Dict],
    no_aug_histories: Dict[str, Dict],
    save_path: Optional[str] = None,
    use_test_metrics: bool = True
) -> pd.DataFrame:
    """
    Create an augmentation impact comparison table.
    
    Args:
        aug_histories: Dict mapping model names to histories WITH augmentation
        no_aug_histories: Dict mapping model names to histories WITHOUT augmentation
        save_path: Optional path to save the CSV
        use_test_metrics: If True, compare test metrics; else use val
        
    Returns:
        pandas DataFrame with augmentation comparison
    """
    rows = []
    
    for model_name in aug_histories.keys():
        if model_name not in no_aug_histories:
            continue
        
        hist_aug = aug_histories[model_name]
        hist_no_aug = no_aug_histories[model_name]
        
        # Get accuracy values
        if use_test_metrics and hist_aug.get('test_acc') and hist_no_aug.get('test_acc'):
            acc_aug = hist_aug['test_acc']
            acc_no_aug = hist_no_aug['test_acc']
            metric_type = 'Test'
        else:
            acc_aug = hist_aug.get('best_val_acc') or (max(hist_aug['val_acc']) if 'val_acc' in hist_aug else None)
            acc_no_aug = hist_no_aug.get('best_val_acc') or (max(hist_no_aug['val_acc']) if 'val_acc' in hist_no_aug else None)
            metric_type = 'Val'
        
        improvement = acc_aug - acc_no_aug if acc_aug and acc_no_aug else None
        
        row = {
            'Model': model_name,
            f'With Augmentation ({metric_type})': acc_aug,
            f'Without Augmentation ({metric_type})': acc_no_aug,
            'Improvement': improvement,
            'Improvement %': f"+{improvement:.2f}%" if improvement and improvement > 0 else f"{improvement:.2f}%" if improvement else None
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Round numeric columns
    numeric_cols = df.select_dtypes(include=['float64', 'float32']).columns
    for col in numeric_cols:
        df[col] = df[col].round(2)
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved augmentation table to {save_path}")
    
    return df


def create_finetune_table(
    finetune_histories: Dict[str, Dict],
    scratch_histories: Dict[str, Dict],
    save_path: Optional[str] = None,
    use_test_metrics: bool = True
) -> pd.DataFrame:
    """
    Create a fine-tuning vs training from scratch comparison table.
    
    Args:
        finetune_histories: Dict mapping model names to histories for fine-tuned
        scratch_histories: Dict mapping model names to histories for from-scratch
        save_path: Optional path to save the CSV
        use_test_metrics: If True, compare test metrics; else use val
        
    Returns:
        pandas DataFrame with fine-tuning comparison
    """
    rows = []
    
    for model_name in finetune_histories.keys():
        # Find matching scratch history (remove _finetune suffix for matching)
        scratch_key = model_name.replace('_finetune', '_scratch')
        if scratch_key not in scratch_histories:
            # Try alternative naming
            scratch_key = model_name.replace('_finetune', '')
        
        if scratch_key not in scratch_histories:
            print(f"No matching scratch history found for {model_name}")
            continue
        
        hist_ft = finetune_histories[model_name]
        hist_scratch = scratch_histories[scratch_key]
        
        # Get accuracy values
        if use_test_metrics and hist_ft.get('test_acc') and hist_scratch.get('test_acc'):
            acc_ft = hist_ft['test_acc']
            acc_scratch = hist_scratch['test_acc']
            metric_type = 'Test'
        else:
            acc_ft = hist_ft.get('best_val_acc') or (max(hist_ft['val_acc']) if 'val_acc' in hist_ft else None)
            acc_scratch = hist_scratch.get('best_val_acc') or (max(hist_scratch['val_acc']) if 'val_acc' in hist_scratch else None)
            metric_type = 'Val'
        
        improvement = acc_ft - acc_scratch if acc_ft and acc_scratch else None
        
        row = {
            'Model': model_name.replace('_finetune', ''),
            f'Fine-tuned ({metric_type})': acc_ft,
            f'From Scratch ({metric_type})': acc_scratch,
            'Improvement': improvement,
            'Fine-tuning Better': 'Yes' if improvement and improvement > 0 else 'No'
        }
        rows.append(row)
    
    df = pd.DataFrame(rows)
    
    # Round numeric columns
    numeric_cols = df.select_dtypes(include=['float64', 'float32']).columns
    for col in numeric_cols:
        df[col] = df[col].round(2)
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved fine-tuning table to {save_path}")
    
    return df


def create_class_accuracy_table(
    class_accuracies: Dict[str, Dict[str, float]],
    class_names: List[str],
    save_path: Optional[str] = None
) -> pd.DataFrame:
    """
    Create a table of class-level accuracies across models.
    
    Args:
        class_accuracies: Dict mapping model names to {class_name: accuracy}
        class_names: List of class names
        save_path: Optional path to save the CSV
        
    Returns:
        pandas DataFrame with class accuracies
    """
    # Create data with models as rows and classes as columns
    data = {}
    data['Model'] = list(class_accuracies.keys())
    
    for class_name in class_names:
        data[class_name] = [
            class_accuracies[model].get(class_name, 0.0) 
            for model in class_accuracies.keys()
        ]
    
    # Add average column
    data['Average'] = [
        sum(class_accuracies[model].values()) / len(class_names) 
        for model in class_accuracies.keys()
    ]
    
    df = pd.DataFrame(data)
    
    # Round values
    for col in df.columns[1:]:
        df[col] = df[col].round(2)
    
    if save_path:
        df.to_csv(save_path, index=False)
        print(f"Saved class accuracy table to {save_path}")
    
    return df


def print_comparison_summary(df: pd.DataFrame, title: str = "Results Comparison"):
    """
    Print a formatted comparison summary.
    
    Args:
        df: DataFrame with comparison results
        title: Title for the summary
    """
    print("\n" + "=" * 80)
    print(title)
    print("=" * 80)
    print(df.to_string(index=False))
    print("=" * 80 + "\n")


def print_augmentation_summary(
    aug_histories: Dict[str, Dict],
    no_aug_histories: Dict[str, Dict]
):
    """
    Print a formatted augmentation impact summary.
    
    Args:
        aug_histories: Histories with augmentation
        no_aug_histories: Histories without augmentation
    """
    print("\n" + "=" * 70)
    print("AUGMENTATION IMPACT SUMMARY")
    print("=" * 70)
    print(f"{'Model':<25} {'With Aug':>15} {'Without Aug':>15} {'Improvement':>15}")
    print("-" * 70)
    
    for model_name in aug_histories.keys():
        if model_name not in no_aug_histories:
            continue
            
        hist_aug = aug_histories[model_name]
        hist_no_aug = no_aug_histories[model_name]
        
        val_acc_key = 'val_acc' if 'val_acc' in hist_aug else 'test_acc'
        
        acc_aug = max(hist_aug[val_acc_key]) if val_acc_key in hist_aug else 0
        acc_no_aug = max(hist_no_aug[val_acc_key]) if val_acc_key in hist_no_aug else 0
        improvement = acc_aug - acc_no_aug
        
        print(f"{model_name:<25} {acc_aug:>14.2f}% {acc_no_aug:>14.2f}% {improvement:>+14.2f}%")
    
    print("=" * 70 + "\n")
