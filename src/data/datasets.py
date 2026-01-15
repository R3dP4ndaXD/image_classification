"""Dataset classes for Imagebits and Land Patches."""

import numpy as np
from pathlib import Path
from PIL import Image
from torch.utils.data import Dataset


# Class mappings
IMAGEBITS_CLASSES = {
    '1': 'airplane', '2': 'bird', '3': 'car', '4': 'cat', '5': 'deer',
    '6': 'dog', '7': 'horse', '8': 'monkey', '9': 'ship', '10': 'truck'
}

LAND_PATCHES_CLASSES = [
    'AnnualCrop', 'Forest', 'HerbaceousVegetation', 'Highway', 'Industrial',
    'Pasture', 'PermanentCrop', 'Residential', 'River', 'SeaLake'
]


class ImagebitsDataset(Dataset):
    """Dataset for Imagebits (96x96 RGB images, 10 classes).
    
    Args:
        root_path: Path to imagebits directory
        split: 'train', 'val', or 'test'
        transform: Albumentations transform pipeline
    """
    def __init__(self, root_path, split='train', transform=None):
        self.root_path = Path(root_path) / split
        self.transform = transform
        self.samples = []
        self.classes = IMAGEBITS_CLASSES
        
        if not self.root_path.exists():
            raise ValueError(f"Split '{split}' not found at {self.root_path}. "
                           f"Run 'python scripts/create_val_split.py' to create validation split.")
        
        # Load all image paths and labels
        for class_folder in sorted(self.root_path.iterdir()):
            if class_folder.is_dir():
                label = int(class_folder.name) - 1  # Convert 1-10 to 0-9
                for img_path in class_folder.glob('*.png'):
                    self.samples.append((img_path, label))
                for img_path in class_folder.glob('*.jpg'):
                    self.samples.append((img_path, label))
        
        print(f"[Imagebits] Loaded {len(self.samples)} images from {split} set")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = np.array(Image.open(img_path).convert('RGB'))
        
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, label


class LandPatchesDataset(Dataset):
    """Dataset for Land Patches (64x64 RGB satellite images, 10 classes).
    
    Args:
        root_path: Path to land_patches directory
        split: 'train', 'val', or 'test'
        transform: Albumentations transform pipeline
    """
    def __init__(self, root_path, split='train', transform=None):
        self.root_path = Path(root_path) / split
        self.transform = transform
        self.samples = []
        self.classes = LAND_PATCHES_CLASSES
        self.class_to_idx = {name: idx for idx, name in enumerate(LAND_PATCHES_CLASSES)}
        
        # Load all image paths and labels
        for class_name in LAND_PATCHES_CLASSES:
            class_path = self.root_path / class_name
            if class_path.exists():
                label = self.class_to_idx[class_name]
                for img_path in class_path.glob('*.jpg'):
                    self.samples.append((img_path, label))
                for img_path in class_path.glob('*.png'):
                    self.samples.append((img_path, label))
        
        print(f"[LandPatches] Loaded {len(self.samples)} images from {split} set")
    
    def __len__(self):
        return len(self.samples)
    
    def __getitem__(self, idx):
        img_path, label = self.samples[idx]
        image = np.array(Image.open(img_path).convert('RGB'))
        
        if self.transform:
            transformed = self.transform(image=image)
            image = transformed['image']
        
        return image, label
