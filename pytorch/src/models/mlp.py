# src/models/mlp.py: Configurable fully-connected MLP for flat input vectors.

import torch.nn as nn


class MLP(nn.Module):
    """Fully-connected MLP with configurable hidden layers and dropout."""

    def __init__(self, in_features, out_features, hidden=[256, 128], dropout_p=0.0):
        super().__init__()
        layers = []
        in_size = in_features
        for h in hidden:
            layers += [nn.Linear(in_size, h), nn.ReLU(), nn.Dropout(dropout_p)]
            in_size = h
        layers.append(nn.Linear(in_size, out_features))
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)
