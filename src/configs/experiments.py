"""Experiment configurations for all models."""

import torch.nn as nn

# Base configurations
BASE_CONFIG = {
    'epochs': 50,
    'lr': 0.001,
    'weight_decay': 1e-4,
    'optimizer': 'adam',
    'scheduler': 'cosine',  # CosineAnnealingLR
    'min_lr': 1e-6,
}

# All experiment configurations
EXPERIMENTS = {
    # =========================================================================
    # MLP Experiments
    # =========================================================================
    'mlp_aug': {
        **BASE_CONFIG,
        'name': 'mlp_aug',
        'model': 'mlp',
        'augmentation': True,
        'description': 'MLP with augmentation',
    },
    'mlp_no_aug': {
        **BASE_CONFIG,
        'name': 'mlp_no_aug',
        'model': 'mlp',
        'augmentation': False,
        'description': 'MLP without augmentation',
    },
    
    # =========================================================================
    # DeepConvNet Experiments (4 combinations: BN x Augmentation)
    # =========================================================================
    'deepconvnet_bn_aug': {
        **BASE_CONFIG,
        'name': 'deepconvnet_bn_aug',
        'model': 'deepconvnet',
        'batch_norm': True,
        'augmentation': True,
        'description': 'DeepConvNet with BatchNorm and augmentation',
    },
    'deepconvnet_bn_no_aug': {
        **BASE_CONFIG,
        'name': 'deepconvnet_bn_no_aug',
        'model': 'deepconvnet',
        'batch_norm': True,
        'augmentation': False,
        'description': 'DeepConvNet with BatchNorm, no augmentation',
    },
    'deepconvnet_no_bn_aug': {
        **BASE_CONFIG,
        'name': 'deepconvnet_no_bn_aug',
        'model': 'deepconvnet',
        'batch_norm': False,
        'augmentation': True,
        'description': 'DeepConvNet without BatchNorm, with augmentation',
    },
    'deepconvnet_no_bn_no_aug': {
        **BASE_CONFIG,
        'name': 'deepconvnet_no_bn_no_aug',
        'model': 'deepconvnet',
        'batch_norm': False,
        'augmentation': False,
        'description': 'DeepConvNet without BatchNorm or augmentation',
    },
    
    # =========================================================================
    # CustomSEResNet Experiments
    # =========================================================================
    'seresnet_aug': {
        **BASE_CONFIG,
        'name': 'seresnet_aug',
        'model': 'seresnet',
        'augmentation': True,
        'layers': [2, 2, 2, 2],  # SE-ResNet18 style
        'description': 'SE-ResNet with augmentation',
    },
    'seresnet_no_aug': {
        **BASE_CONFIG,
        'name': 'seresnet_no_aug',
        'model': 'seresnet',
        'augmentation': False,
        'layers': [2, 2, 2, 2],
        'description': 'SE-ResNet without augmentation',
    },
    
    # =========================================================================
    # CustomDenseNet Experiments (lightweight config)
    # =========================================================================
    'densenet_aug': {
        **BASE_CONFIG,
        'name': 'densenet_aug',
        'model': 'densenet',
        'augmentation': True,
        'growth_rate': 12,
        'block_config': (4, 6, 8),  # Lightweight config
        'description': 'DenseNet (lightweight) with augmentation',
    },
    'densenet_no_aug': {
        **BASE_CONFIG,
        'name': 'densenet_no_aug',
        'model': 'densenet',
        'augmentation': False,
        'growth_rate': 12,
        'block_config': (4, 6, 8),
        'description': 'DenseNet (lightweight) without augmentation',
    },
}


def get_experiment_config(name):
    """Get experiment configuration by name.
    
    Args:
        name: Experiment name (e.g., 'mlp_aug', 'deepconvnet_bn_aug')
        
    Returns:
        Configuration dict
    """
    if name not in EXPERIMENTS:
        available = list(EXPERIMENTS.keys())
        raise ValueError(f"Unknown experiment '{name}'. Available: {available}")
    return EXPERIMENTS[name].copy()


def list_experiments():
    """Print all available experiments."""
    print("\nAvailable experiments:")
    print("=" * 70)
    
    categories = {
        'MLP': [k for k in EXPERIMENTS if k.startswith('mlp')],
        'DeepConvNet': [k for k in EXPERIMENTS if k.startswith('deepconvnet')],
        'SE-ResNet': [k for k in EXPERIMENTS if k.startswith('seresnet')],
        'DenseNet': [k for k in EXPERIMENTS if k.startswith('densenet')],
    }
    
    for category, exps in categories.items():
        print(f"\n{category}:")
        for exp_name in exps:
            exp = EXPERIMENTS[exp_name]
            aug_str = "✓ aug" if exp.get('augmentation', False) else "✗ aug"
            bn_str = ""
            if 'batch_norm' in exp:
                bn_str = ", ✓ BN" if exp['batch_norm'] else ", ✗ BN"
            print(f"  - {exp_name:<30} ({aug_str}{bn_str})")
    
    print("\n" + "=" * 70)
