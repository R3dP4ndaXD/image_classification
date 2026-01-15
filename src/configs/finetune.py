"""Fine-tuning experiment configurations."""

# Base fine-tuning config (lower LR, fewer epochs)
FINETUNE_BASE_CONFIG = {
    'epochs': 30,
    'lr': 0.0001,  # Lower learning rate for fine-tuning
    'weight_decay': 1e-4,
    'optimizer': 'adam',
    'scheduler': 'cosine',
    'min_lr': 1e-7,
}

# Base config for training from scratch on target dataset
SCRATCH_BASE_CONFIG = {
    'epochs': 30,
    'lr': 0.001,  # Higher learning rate for scratch training
    'weight_decay': 1e-4,
    'optimizer': 'adam',
    'scheduler': 'cosine',
    'min_lr': 1e-6,
}

# Fine-tuning experiments
FINETUNE_EXPERIMENTS = {
    # =========================================================================
    # DeepConvNet Fine-tuning (Imagebits → Land Patches)
    # =========================================================================
    'deepconvnet_bn_aug_finetune': {
        **FINETUNE_BASE_CONFIG,
        'name': 'deepconvnet_bn_aug_finetune',
        'model': 'deepconvnet',
        'batch_norm': True,
        'augmentation': True,
        'pretrained_checkpoint': 'deepconvnet_bn_aug_imagebits_best.pth',
        'source_dataset': 'imagebits',
        'target_dataset': 'land_patches',
        'resize_to': 96,  # Resize target to match source input size
        'freeze_backbone': False,  # Fine-tune all layers
        'description': 'Fine-tune DeepConvNet (BN) with augmentation from Imagebits to Land Patches',
    },
    'deepconvnet_bn_no_aug_finetune': {
        **FINETUNE_BASE_CONFIG,
        'name': 'deepconvnet_bn_no_aug_finetune',
        'model': 'deepconvnet',
        'batch_norm': True,
        'augmentation': False,
        'pretrained_checkpoint': 'deepconvnet_bn_no_aug_imagebits_best.pth',
        'source_dataset': 'imagebits',
        'target_dataset': 'land_patches',
        'resize_to': 96,  # Resize target to match source input size
        'freeze_backbone': False,  # Fine-tune all layers
        'description': 'Fine-tune DeepConvNet (BN) without augmentation from Imagebits to Land Patches',
    },
    'deepconvnet_bn_aug_finetune_frozen': {
        **FINETUNE_BASE_CONFIG,
        'name': 'deepconvnet_bn_aug_finetune_frozen',
        'model': 'deepconvnet',
        'batch_norm': True,
        'augmentation': True,
        'pretrained_checkpoint': 'deepconvnet_bn_aug_imagebits_best.pth',
        'source_dataset': 'imagebits',
        'target_dataset': 'land_patches',
        'resize_to': 96,
        'freeze_backbone': True,  # Only train classifier
        'description': 'Fine-tune DeepConvNet (BN) with augmentation and frozen backbone from Imagebits to Land Patches',
    },
    
    # =========================================================================
    # SE-ResNet Fine-tuning (Imagebits → Land Patches)
    # =========================================================================
    'seresnet_aug_finetune': {
        **FINETUNE_BASE_CONFIG,
        'name': 'seresnet_aug_finetune',
        'model': 'seresnet',
        'augmentation': True,
        'layers': [2, 2, 2, 2],
        'pretrained_checkpoint': 'seresnet_aug_imagebits_best.pth',
        'source_dataset': 'imagebits',
        'target_dataset': 'land_patches',
        'resize_to': 96,
        'freeze_backbone': False,
        'description': 'Fine-tune SE-ResNet with augmentation from Imagebits to Land Patches',
    },
    'seresnet_no_aug_finetune': {
        **FINETUNE_BASE_CONFIG,
        'name': 'seresnet_no_aug_finetune',
        'model': 'seresnet',
        'augmentation': False,
        'layers': [2, 2, 2, 2],
        'pretrained_checkpoint': 'seresnet_no_aug_imagebits_best.pth',
        'source_dataset': 'imagebits',
        'target_dataset': 'land_patches',
        'resize_to': 96,
        'freeze_backbone': False,
        'description': 'Fine-tune SE-ResNet without augmentation from Imagebits to Land Patches',
    },
    # =========================================================================
    # DenseNet Fine-tuning (Imagebits → Land Patches)
    # =========================================================================
    'densenet_aug_finetune': {
        **FINETUNE_BASE_CONFIG,
        'name': 'densenet_aug_finetune',
        'model': 'densenet',
        'augmentation': True,
        'growth_rate': 12,
        'block_config': (4, 6, 8),
        'pretrained_checkpoint': 'densenet_aug_imagebits_best.pth',
        'source_dataset': 'imagebits',
        'target_dataset': 'land_patches',
        'resize_to': 96,
        'freeze_backbone': False,
        'description': 'Fine-tune DenseNet with augmentation from Imagebits to Land Patches',
    },
    
    # =========================================================================
    # Training from Scratch on Land Patches (for comparison)
    # =========================================================================
    'mlp_scratch': {
        **SCRATCH_BASE_CONFIG,
        'name': 'mlp_scratch',
        'model': 'mlp',
        'augmentation': True,
        'hidden_sizes': [512, 256],
        'dropout': 0.5,
        'pretrained_checkpoint': None,
        'target_dataset': 'land_patches',
        'resize_to': 96,  # Same resize for fair comparison with finetune
        'description': 'Train MLP from scratch on Land Patches (96x96)',
    },
    'mlp_scratch_64': {
        **SCRATCH_BASE_CONFIG,
        'name': 'mlp_scratch_64',
        'model': 'mlp',
        'augmentation': True,
        'hidden_sizes': [512, 256],
        'dropout': 0.5,
        'pretrained_checkpoint': None,
        'target_dataset': 'land_patches',
        'resize_to': 64,  # Native resolution
        'description': 'Train MLP from scratch on Land Patches (64x64)',
    },
    'deepconvnet_bn_aug_scratch': {
        **SCRATCH_BASE_CONFIG,
        'name': 'deepconvnet_bn_aug_scratch',
        'model': 'deepconvnet',
        'batch_norm': True,
        'augmentation': True,
        'pretrained_checkpoint': None,  # No pre-training
        'target_dataset': 'land_patches',
        'resize_to': 96,  # Same resize for fair comparison
        'description': 'Train DeepConvNet (BN) with augmentation from scratch on Land Patches (96x96)',
    },
    'deepconvnet_bn_aug_scratch_64': {
        **SCRATCH_BASE_CONFIG,
        'name': 'deepconvnet_bn_aug_scratch_64',
        'model': 'deepconvnet',
        'batch_norm': True,
        'augmentation': True,
        'pretrained_checkpoint': None,
        'target_dataset': 'land_patches',
        'resize_to': 64,  # Native resolution
        'description': 'Train DeepConvNet (BN) with augmentation from scratch on Land Patches (64x64)',
    },
    'seresnet_aug_scratch': {
        **SCRATCH_BASE_CONFIG,
        'name': 'seresnet_aug_scratch',
        'model': 'seresnet',
        'augmentation': True,
        'layers': [2, 2, 2, 2],
        'pretrained_checkpoint': None,
        'target_dataset': 'land_patches',
        'resize_to': 96,
        'description': 'Train SE-ResNet with augmentation from scratch on Land Patches (96x96)',
    },
}


def get_finetune_config(name):
    """Get fine-tuning experiment configuration by name."""
    if name not in FINETUNE_EXPERIMENTS:
        available = list(FINETUNE_EXPERIMENTS.keys())
        raise ValueError(f"Unknown fine-tuning experiment '{name}'. Available: {available}")
    return FINETUNE_EXPERIMENTS[name].copy()


def list_finetune_experiments():
    """Print all available fine-tuning experiments."""
    print("\nAvailable fine-tuning experiments:")
    print("=" * 70)
    
    # Group by type
    finetune_exps = [k for k, v in FINETUNE_EXPERIMENTS.items() if v.get('pretrained_checkpoint')]
    scratch_exps = [k for k, v in FINETUNE_EXPERIMENTS.items() if not v.get('pretrained_checkpoint')]
    
    print("\nFine-tuning (transfer learning):")
    for exp_name in finetune_exps:
        exp = FINETUNE_EXPERIMENTS[exp_name]
        frozen = "frozen" if exp.get('freeze_backbone') else "full"
        print(f"  - {exp_name:<35} ({exp['model']}, {frozen})")
    
    print("\nFrom scratch (baseline comparison):")
    for exp_name in scratch_exps:
        exp = FINETUNE_EXPERIMENTS[exp_name]
        size = exp.get('resize_to', 64)
        print(f"  - {exp_name:<35} ({exp['model']}, {size}x{size})")
    
    print("\n" + "=" * 70)
