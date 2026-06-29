# src/models/mlp.py: Configurable fully-connected MLP for flat input vectors.

from src.nn.modules import Module, Sequential, Linear, ReLU, Dropout


class MLP(Module):
    """Fully-connected MLP with configurable hidden layers and dropout."""

    def __init__(self, in_features, out_features, hidden=[256, 128], dropout_p=0.0):
        super().__init__()
        layers = []
        in_size = in_features
        for h in hidden:
            layers += [Linear(in_size, h), ReLU(), Dropout(dropout_p)]
            in_size = h
        layers.append(Linear(in_size, out_features))
        self.net = Sequential(*layers)
        self.params = self.net.params
        self.grads = self.net.grads

    def forward(self, x):
        return self.net(x)

    def backward(self, dout):
        return self.net.backward(dout)

    def train(self):
        self.training = True
        self.net.train()

    def eval(self):
        self.training = False
        self.net.eval()
