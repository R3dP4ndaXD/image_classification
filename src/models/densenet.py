"""CustomDenseNet - DenseNet architecture with dense connections."""

import torch
import torch.nn as nn
import torch.nn.functional as F


class DenseLayer(nn.Module):
    """Single dense layer with bottleneck.
    
    Structure: bn -> relu -> conv1x1 -> bn -> relu -> conv3x3 -> concatenate with input
    """
    def __init__(self, in_channels, growth_rate):
        super(DenseLayer, self).__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.conv1 = nn.Conv2d(in_channels, 4 * growth_rate, kernel_size=1, bias=False)
        self.bn2 = nn.BatchNorm2d(4 * growth_rate)
        self.conv2 = nn.Conv2d(4 * growth_rate, growth_rate, kernel_size=3, padding=1, bias=False)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        out = self.conv1(self.relu(self.bn1(x)))
        out = self.conv2(self.relu(self.bn2(out)))
        return torch.cat([x, out], 1)  # Concatenation (dense connection)


class TransitionBlock(nn.Module):
    """Transition block between dense blocks.
    
    Reduces feature map size by half using average pooling.
    """
    def __init__(self, in_channels, out_channels):
        super(TransitionBlock, self).__init__()
        self.bn = nn.BatchNorm2d(in_channels)
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size=1, bias=False)
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AvgPool2d(2)

    def forward(self, x):
        return self.pool(self.conv(self.relu(self.bn(x))))


class CustomDenseNet(nn.Module):
    """DenseNet architecture with configurable depth.
    
    Args:
        growth_rate: Number of channels added per dense layer
        block_config: Tuple of number of layers in each dense block
                      e.g., (4, 6, 8) for lightweight, (6, 12, 24, 16) for DenseNet-121
        num_classes: Number of output classes
    """
    def __init__(self, growth_rate=12, block_config=(4, 6, 8), num_classes=10):
        super(CustomDenseNet, self).__init__()
        num_init_features = 64
        
        # Initial Conv
        self.features = nn.Sequential(
            nn.Conv2d(3, num_init_features, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(num_init_features),
            nn.ReLU(inplace=True)
        )
        
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            # Dense Block
            for j in range(num_layers):
                self.features.add_module(f'denseblock{i+1}_layer{j}', DenseLayer(num_features, growth_rate))
                num_features += growth_rate
            
            # Transition Block (except for last block)
            if i != len(block_config) - 1:
                out_features = num_features // 2
                self.features.add_module(f'transition{i+1}', TransitionBlock(num_features, out_features))
                num_features = out_features

        self.bn_final = nn.BatchNorm2d(num_features)
        self.relu = nn.ReLU(inplace=True)
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x):
        features = self.features(x)
        out = self.relu(self.bn_final(features))
        out = F.adaptive_avg_pool2d(out, (1, 1))
        out = torch.flatten(out, 1)
        out = self.classifier(out)
        return out
