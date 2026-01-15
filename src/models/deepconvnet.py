"""DeepConvNet - ResNet-style CNN with bottleneck blocks."""

import torch.nn as nn


class EmptyNorm(nn.Module):
    """Identity normalization (no-op) for use when BatchNorm is disabled."""
    def __init__(self, *args, **kwargs):
        super(EmptyNorm, self).__init__()
    
    def forward(self, x):
        return x


def conv3x3(in_planes, out_planes, stride=1, padding=1):
    """3x3 convolution with padding."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=3, stride=stride, padding=padding, bias=False)


def conv1x1(in_planes, out_planes, stride=1):
    """1x1 convolution."""
    return nn.Conv2d(in_planes, out_planes, kernel_size=1, stride=stride, bias=False)


class ConvBlock(nn.Module):
    """Bottleneck residual block.
    
    Structure: 1x1 conv -> norm -> relu -> 3x3 conv -> norm -> relu -> 1x1 conv -> norm -> add identity -> relu
    """
    def __init__(self, bottleneck_channels, block_channels, norm_layer=EmptyNorm):
        super(ConvBlock, self).__init__()
        
        # 1x1 conv (bottleneck)
        self.conv1 = conv1x1(block_channels, bottleneck_channels)
        self.norm1 = norm_layer(bottleneck_channels)
        
        # 3x3 conv
        self.conv2 = conv3x3(bottleneck_channels, bottleneck_channels)
        self.norm2 = norm_layer(bottleneck_channels)
        
        # 1x1 conv (expand)
        self.conv3 = conv1x1(bottleneck_channels, block_channels)
        self.norm3 = norm_layer(block_channels)
        
        self.relu = nn.ReLU(inplace=True)
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.norm1(out)
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.norm2(out)
        out = self.relu(out)
        
        out = self.conv3(out)
        out = self.norm3(out)
        
        out += identity  # Residual connection
        out = self.relu(out)
        
        return out


class DeepConvNet(nn.Module):
    """ResNet-style CNN with bottleneck blocks.
    
    Args:
        norm_layer: Normalization layer (nn.BatchNorm2d or EmptyNorm)
        base_depth: Base number of channels (default: 16)
        expansion: Channel expansion factor (default: 4)
        nr_layer_blocks: Number of ConvBlocks per layer (default: 3)
        num_classes: Number of output classes
    """
    def __init__(self, norm_layer=EmptyNorm, base_depth=16, expansion=4, nr_layer_blocks=3, num_classes=10):
        super(DeepConvNet, self).__init__()
        
        self.norm_layer = norm_layer
        self.base_depth = base_depth
        
        # Initial conv: 96x96 -> 48x48
        self.conv1 = nn.Conv2d(3, base_depth, kernel_size=7, stride=2, padding=3, bias=False)
        self.norm1 = norm_layer(base_depth)
        self.relu = nn.ReLU(inplace=True)
        
        # Layer 1: 64 channels
        depth1 = base_depth * expansion  # 64
        self.conv_depth1 = conv1x1(base_depth, depth1, stride=1)
        self.norm_depth1 = norm_layer(depth1)
        self.layer1 = nn.Sequential(
            *[ConvBlock(base_depth, depth1, norm_layer=norm_layer) for _ in range(nr_layer_blocks)]
        )
        
        # Layer 2: 128 channels, stride=2 (48x48 -> 24x24)
        depth2 = depth1 * 2  # 128
        self.conv_depth2 = conv1x1(depth1, depth2, stride=2)
        self.norm_depth2 = norm_layer(depth2)
        self.layer2 = nn.Sequential(
            *[ConvBlock(base_depth * 2, depth2, norm_layer=norm_layer) for _ in range(nr_layer_blocks)]
        )
        
        # Layer 3: 256 channels, stride=2 (24x24 -> 12x12)
        depth3 = depth2 * 2  # 256
        self.conv_depth3 = conv1x1(depth2, depth3, stride=2)
        self.norm_depth3 = norm_layer(depth3)
        self.layer3 = nn.Sequential(
            *[ConvBlock(base_depth * 4, depth3, norm_layer=norm_layer) for _ in range(nr_layer_blocks)]
        )
        
        # Global average pooling + classifier
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(depth3, num_classes)
    
    def forward(self, x):
        # Initial conv
        x = self.conv1(x)
        x = self.norm1(x)
        x = self.relu(x)
        
        # Layer 1
        x = self.conv_depth1(x)
        x = self.norm_depth1(x)
        x = self.relu(x)
        x = self.layer1(x)
        
        # Layer 2
        x = self.conv_depth2(x)
        x = self.norm_depth2(x)
        x = self.relu(x)
        x = self.layer2(x)
        
        # Layer 3
        x = self.conv_depth3(x)
        x = self.norm_depth3(x)
        x = self.relu(x)
        x = self.layer3(x)
        
        # Global pooling + classifier
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)
        
        return x
