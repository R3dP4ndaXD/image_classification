"""Data augmentation transforms using Albumentations."""

import albumentations as A
from albumentations.pytorch import ToTensorV2


# ImageNet normalization (default)
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Dataset-specific normalization values (computed from training data)
IMAGEBITS_MEAN = [0.4717, 0.4759, 0.4490]
IMAGEBITS_STD = [0.2507, 0.2475, 0.2758]

LAND_PATCHES_MEAN = [0.3483, 0.3846, 0.4113]
LAND_PATCHES_STD = [0.2059, 0.1390, 0.1184]


def get_transforms(dataset='imagebits', augment=True, resize=None, use_imagebits_norm=False):
    """Get augmentation transforms for a dataset.
    
    Args:
        dataset: 'imagebits' or 'land_patches'
        augment: Whether to apply augmentation (for training)
        resize: Optional tuple (height, width) to resize images
        use_imagebits_norm: If True, use Imagebits normalization (for fine-tuning)
        
    Returns:
        Albumentations Compose transform
    """
    transforms_list = []
    
    # Optional resize
    if resize is not None:
        transforms_list.append(A.Resize(resize[0], resize[1]))
    
    if augment:
        if dataset == 'imagebits':
            transforms_list.extend([
                A.HorizontalFlip(p=0.5),
                A.Affine(translate_percent={"x": (-0.1, 0.1), "y": (-0.1, 0.1)}, scale=(0.9, 1.1), rotate=(-15, 15), p=0.5),
                A.CoarseDropout(num_holes_range=(4, 8), hole_height_range=(6, 10), hole_width_range=(6, 10), p=0.3),
                A.OneOf([
                    A.RandomBrightnessContrast(p=1),
                    A.HueSaturationValue(p=1)
                ], p=0.3),
                A.GaussNoise(std_range=(0.02, 0.1), p=0.2),
                A.OneOf([
                    A.CLAHE(clip_limit=2.0, tile_grid_size=(8, 8), p=1),
                    A.Sharpen(alpha=(0.2, 0.5), lightness=(0.5, 1.0), p=1)
                ], p=0.3),
            ])
        elif dataset == 'land_patches':
            transforms_list.extend([
                A.D4(p=0.5),  # All 8 symmetries (rotations + flips)
                A.Transpose(p=0.5),
                A.OneOf([
                    A.RandomFog(fog_coef_range=(0.1, 0.3), p=1),
                    A.RandomShadow(shadow_roi=(0, 0, 1, 1), p=1)
                ], p=0.2),
                A.GaussianBlur(blur_limit=(3, 5), p=0.2),
                A.RandomBrightnessContrast(p=0.3),
                A.OneOf([
                    A.CLAHE(p=1),
                    A.OpticalDistortion(p=1),
                    A.RGBShift(p=1)
                ], p=0.3),
            ])
    
    # Select normalization based on dataset and fine-tuning flag
    if dataset == 'imagebits' or use_imagebits_norm:
        # Use Imagebits normalization (also for fine-tuning on land_patches)
        norm_mean = IMAGEBITS_MEAN
        norm_std = IMAGEBITS_STD
    else:
        # Use Land Patches normalization (training from scratch)
        norm_mean = LAND_PATCHES_MEAN
        norm_std = LAND_PATCHES_STD
    
    # Normalize and convert to tensor
    transforms_list.extend([
        A.Normalize(mean=norm_mean, std=norm_std),
        ToTensorV2()
    ])
    
    return A.Compose(transforms_list)


def get_test_transforms(img_size=None, dataset='imagebits', use_imagebits_norm=False):
    """Get test/validation transforms (no augmentation).
    
    Args:
        img_size: Optional image size to resize to (int or tuple)
        dataset: 'imagebits' or 'land_patches'
        use_imagebits_norm: If True, use Imagebits normalization (for fine-tuning)
        
    Returns:
        Albumentations Compose transform
    """
    resize = (img_size, img_size) if isinstance(img_size, int) else img_size
    return get_transforms(dataset=dataset, augment=False, resize=resize, use_imagebits_norm=use_imagebits_norm)
