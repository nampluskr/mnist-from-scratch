# src/models/cnn.py: Configurable CNN for (B, C, 28, 28) image input.

import numpy as np

from src.nn.modules import Module, Sequential, Linear, ReLU, Conv2d, MaxPool2d, Flatten, Dropout


class CNN(Module):
    """CNN with two Conv-ReLU-MaxPool blocks followed by a linear head."""

    def __init__(self, in_channels, out_features, dropout_p=0.0, xp=np):
        super().__init__()
        self.xp = xp
        flat_size = 64 * 7 * 7  # 28x28 -> 2x MaxPool2d(2) -> 7x7
        layers = [
            Conv2d(in_channels, 32, kernel_size=3, padding=1, xp=xp),
            ReLU(),
            MaxPool2d(2, xp=xp),
            Conv2d(32, 64, kernel_size=3, padding=1, xp=xp),
            ReLU(),
            MaxPool2d(2, xp=xp),
            Flatten(),
            Linear(flat_size, 128, xp=xp),
            ReLU(),
            Dropout(dropout_p, xp=xp),
            Linear(128, out_features, xp=xp),
        ]
        self.net = Sequential(*layers)
        self.params = self.net.params
        self.grads = self.net.grads

    def forward(self, x):
        return self.net(self.xp.asarray(x))

    def backward(self, dout):
        return self.net.backward(dout)

    def train(self):
        self.training = True
        self.net.train()

    def eval(self):
        self.training = False
        self.net.eval()
