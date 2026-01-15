"""MLP (Multi-Layer Perceptron) Architecture."""

import torch.nn as nn


class MLP(nn.Module):
    """Basic MLP for image classification.
    
    Args:
        num_classes: Number of output classes
        input_size: Flattened input size (C * H * W)
        hidden_sizes: List of hidden layer sizes
        dropout: Dropout probability
    """
    def __init__(self, num_classes=10, input_size=3*96*96, hidden_sizes=[512, 256], dropout=0.5):
        super(MLP, self).__init__()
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
        x = x.view(x.size(0), -1)  # Flatten: (B, C, H, W) -> (B, C*H*W)
        x = self.features(x)
        x = self.classifier(x)
        return x
