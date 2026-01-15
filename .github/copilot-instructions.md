# Copilot Instructions - Image Classification Project

## Project Overview
ML homework project implementing image classification using neural networks (MLP and CNN) on two datasets. **No pre-trained backbones allowed** - all models must be trained from scratch.

## Datasets

### Imagebits (`imagebits/`)
- **Structure**: `train/` and `test/` with folders `1-10` representing classes
- **Classes**: airplane(1), bird(2), car(3), cat(4), deer(5), dog(6), horse(7), monkey(8), ship(9), truck(10)
- **Size**: 8,000 train (800/class), 5,000 test (500/class)
- **Resolution**: 96×96 pixels, RGB (3 channels)

### Land Patches (`land_patches/`)
- **Structure**: `train/`, `val/`, `test/` with named class folders
- **Classes**: AnnualCrop, Forest, HerbaceousVegetation, Highway, Industrial, Pasture, PermanentCrop, Residential, River, SeaLake
- **Size**: 10,000 total images across 10 classes
- **Resolution**: 64×64 pixels, RGB satellite imagery

## Project Structure
```
image_classification/
├── models/           # MLP and CNN architecture definitions
├── utils/            # Data loading, augmentation pipelines, metrics
├── notebooks/        # Exploration, training experiments, visualization
├── checkpoints/      # Saved model weights (.pth files)
├── results/          # Plots, confusion matrices, comparison tables
├── imagebits/        # Dataset (train/, test/)
└── land_patches/     # Dataset (train/, val/, test/)
```

## Required Implementations

1. **Data Exploration**: Class balance analysis, intra/inter-class variability visualization
2. **MLP Architecture**: Flatten images → fully connected layers (input: 96×96×3=27648 or 64×64×3=12288)
3. **CNN Architecture**: DeepConvNet (ResNet-style bottleneck blocks) with optional BatchNorm
4. **Fine-tuning**: Transfer Imagebits CNN → Land Patches (resize to common resolution, e.g., 64×64 or 96×96)

## MLP Architecture

Basic MLP from tutorial:
```python
class MLP(nn.Module):
    def __init__(self, num_classes=10, input_size=3*32*32):
        super(MLP, self).__init__()
        self.fc1 = nn.Linear(input_size, 256)
        self.fc2 = nn.Linear(256, 256)
        self.fc3 = nn.Linear(256, num_classes)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = x.view(x.size(0), -1)  # Flatten
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
```

**Potential improvements:**
- Add Dropout layers between FC layers for regularization
- Add BatchNorm1d after each FC layer
- Increase hidden layer sizes (512, 1024) for larger images
- Add more hidden layers for complex patterns

```python
# Improved MLP with regularization
class ImprovedMLP(nn.Module):
    def __init__(self, num_classes=10, input_size=3*96*96, hidden_sizes=[512, 256], dropout=0.5):
        super(ImprovedMLP, self).__init__()
        layers = []
        prev_size = input_size
        for hidden_size in hidden_sizes:
            layers.extend([
                nn.Linear(prev_size, hidden_size),
                nn.BatchNorm1d(hidden_size),
                nn.ReLU(inplace=True),
                nn.Dropout(dropout)
            ])
            prev_size = hidden_size
        self.features = nn.Sequential(*layers)
        self.classifier = nn.Linear(prev_size, num_classes)

    def forward(self, x):
        x = x.view(x.size(0), -1)
        x = self.features(x)
        x = self.classifier(x)
        return x
```

## LeNet Architecture (Optional Baseline)

Simple CNN baseline - useful for comparison before DeepConvNet:
```python
class LeNet(nn.Module):
    def __init__(self, num_classes=10, input_size=32):
        super(LeNet, self).__init__()
        self.conv1 = nn.Conv2d(3, 6, kernel_size=5)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(6, 16, kernel_size=5)
        # Calculate FC input size based on input image size
        fc_size = self._get_fc_size(input_size)
        self.fc1 = nn.Linear(fc_size, 120)
        self.fc2 = nn.Linear(120, 84)
        self.fc3 = nn.Linear(84, num_classes)
        self.relu = nn.ReLU(inplace=True)

    def _get_fc_size(self, input_size):
        # After conv1 (k=5): size - 4, after pool: // 2
        # After conv2 (k=5): size - 4, after pool: // 2
        size = ((input_size - 4) // 2 - 4) // 2
        return 16 * size * size

    def forward(self, x):
        x = self.pool(self.relu(self.conv1(x)))
        x = self.pool(self.relu(self.conv2(x)))
        x = x.view(x.size(0), -1)
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x
```

**Note:** LeNet works best with 32×32 images. For 96×96 or 64×64, consider resizing or adapting FC sizes.

## CNN Architecture (DeepConvNet)

Reference implementation in [lab8_nn_in_pytorch_skel.ipynb](lab8_nn_in_pytorch_skel.ipynb).

### Key Components
```python
# Helper convolutions
def conv3x3(in_planes, out_planes, stride=1, padding=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=padding, bias=False)

def conv1x1(in_planes, out_planes, stride=1):
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)

# Empty norm (identity) for when BatchNorm is OFF
class EmptyNorm(nn.Module):
    def __init__(self, *args, **kwargs):
        super(EmptyNorm, self).__init__()
    def forward(self, input):
        return input
```

### ConvBlock (Bottleneck Residual Block)
- 1×1 conv (bottleneck) → Norm → ReLU
- 3×3 conv → Norm → ReLU  
- 1×1 conv (expand) → Norm
- Add identity (residual connection) → ReLU

### DeepConvNet Architecture
- Initial: Conv2d(3, 16, k=7, stride=2, padding=3) → Norm → ReLU
- Depth transform + Layer 1: 3× ConvBlock (64 channels)
- Depth transform + Layer 2: 3× ConvBlock (128 channels, stride=2)
- Depth transform + Layer 3: 3× ConvBlock (256 channels, stride=2)
- AdaptiveAvgPool2d((1,1)) → Flatten → FC(256, num_classes)

### Configuration Flags
- `flag_batch_norm`: `'ON'` uses `nn.BatchNorm2d`, `'OFF'` uses `EmptyNorm`
- `flag_regularize`: When `True`, adds weight decay to optimizer

## Training Configuration

```python
# Hyperparameters
lr_init = 0.001                    # Initial learning rate
lr_factor = 0.1                    # Learning rate decay factor
weight_decay_factor = 1e-4         # L2 regularization (if flag_regularize=True)
lr_schedule_milestones = [50e3, 75e3, 100e3]  # Iteration milestones

# Loss function
criterion = nn.CrossEntropyLoss()

# Optimizer options
optimizer = torch.optim.Adam(net.parameters(), lr=lr_init)
# OR with regularization:
optimizer = torch.optim.Adam(net.parameters(), lr=lr_init, weight_decay=weight_decay_factor)
# OR SGD alternative:
optimizer = torch.optim.SGD(net.parameters(), lr=lr_init, momentum=0.9, weight_decay=weight_decay_factor)

# Learning rate scheduler
lr_scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=lr_schedule_milestones, gamma=lr_factor)
```

## Data Augmentation (Albumentations)

### Imagebits Pipeline
```python
A.Compose([
    A.HorizontalFlip(p=0.5),
    A.Affine(scale=(0.8, 1.2), rotate=(-15, 15), p=0.5),
    A.CoarseDropout(hole_height_range=(4, 8), hole_width_range=(4, 8), p=0.3),
    A.RandomBrightnessContrast(p=0.3),
    A.HueSaturationValue(p=0.3),
    A.GaussNoise(p=0.2),
    A.OneOf([A.CLAHE(), A.Sharpen(), A.Solarize()], p=0.3),
    A.ShiftScaleRotate(p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])
```

### Land Patches Pipeline
```python
A.Compose([
    A.D4(p=0.5),  # SquareSymmetry: all 8 symmetries (rotations + flips)
    A.Transpose(p=0.5),
    A.OneOf([A.RandomFog(p=1), A.RandomShadow(p=1)], p=0.2),
    A.GaussianBlur(p=0.2),
    A.ChannelDropout(p=0.1),
    A.RandomBrightnessContrast(p=0.3),
    A.OneOf([A.CLAHE(), A.OpticalDistortion(), A.RGBShift()], p=0.3),
    A.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ToTensorV2()
])
```

## Technical Stack
- **Framework**: PyTorch
- **Augmentation**: Albumentations
- **Visualization**: Matplotlib/Seaborn

## Evaluation Deliverables
- Training/validation loss curves (same plot)
- Accuracy/F1 metric curves (separate plot)
- Comparison table: architecture configs vs performance metrics
- Confusion matrices for best models

## Code Conventions
- Document all hyperparameters: optimizer, lr, batch_size, epochs, regularization
- Plot augmented vs non-augmented results on same graph
- Justify every architectural and hyperparameter choice in comments

## Important Constraints
- ❌ NO pre-trained external backbones (ImageNet, etc.)
- ✅ Fine-tuning your own Imagebits model on Land Patches is allowed
- ⚠️ Resize images to same resolution when fine-tuning (64×64 recommended)
