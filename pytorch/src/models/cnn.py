# src/models/cnn.py: Configurable CNN for (B, C, 28, 28) image input.

import torch.nn as nn


class CNN(nn.Module):
    """CNN with two Conv-ReLU-MaxPool blocks followed by a linear head."""

    def __init__(self, in_channels, out_features, dropout_p=0.0):
        super().__init__()
        flat_size = 64 * 7 * 7  # 28x28 -> 2x MaxPool2d(2) -> 7x7
        self.net = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Flatten(),
            nn.Linear(flat_size, 128),
            nn.ReLU(),
            nn.Dropout(dropout_p),
            nn.Linear(128, out_features),
        )

    def forward(self, x):
        return self.net(x)
