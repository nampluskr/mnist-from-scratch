# src/nn/modules.py: Neural network module base class and layer implementations.

import numpy as np
from src.nn.functional import sigmoid


class Module:
    """Base class for all neural network modules."""

    def __init__(self):
        self.params = []
        self.grads = []
        self.training = True

    def __call__(self, x):
        return self.forward(x)

    def forward(self, x):
        raise NotImplementedError

    def backward(self, dout):
        raise NotImplementedError

    def train(self):
        self.training = True

    def eval(self):
        self.training = False


class Sequential(Module):
    """Container that chains modules in order."""

    def __init__(self, *layers):
        super().__init__()
        self.layers = list(layers)
        for layer in self.layers:
            self.params.extend(layer.params)
            self.grads.extend(layer.grads)

    def forward(self, x):
        for layer in self.layers:
            x = layer(x)
        return x

    def backward(self, dout):
        for layer in reversed(self.layers):
            dout = layer.backward(dout)
        return dout

    def train(self):
        self.training = True
        for layer in self.layers:
            layer.train()

    def eval(self):
        self.training = False
        for layer in self.layers:
            layer.eval()


class Linear(Module):
    """Fully-connected linear layer with He initialization."""

    def __init__(self, in_features, out_features, xp=np):
        super().__init__()
        self.xp = xp
        scale = np.sqrt(2.0 / in_features)
        self.w = xp.asarray((np.random.randn(in_features, out_features) * scale).astype(np.float32))
        self.b = xp.zeros(out_features, dtype=np.float32)
        self.grad_w = xp.zeros_like(self.w)
        self.grad_b = xp.zeros_like(self.b)
        self.params = [self.w, self.b]
        self.grads = [self.grad_w, self.grad_b]
        self._x = None

    def forward(self, x):
        self._x = x
        return self.xp.dot(x, self.w) + self.b

    def backward(self, dout):
        self.grad_w[...] = self.xp.dot(self._x.T, dout)
        self.grad_b[...] = self.xp.sum(dout, axis=0)
        return self.xp.dot(dout, self.w.T)


class Sigmoid(Module):
    """Sigmoid activation."""

    def forward(self, x):
        self._out = sigmoid(x)
        return self._out

    def backward(self, dout):
        return dout * self._out * (1.0 - self._out)


class ReLU(Module):
    """ReLU activation."""

    def forward(self, x):
        self._mask = x > 0
        return x * self._mask

    def backward(self, dout):
        return dout * self._mask


def _im2col(x, kernel_size, stride=1, padding=0, xp=np):
    """Convert input to column matrix for convolution."""
    B, C, H, W = x.shape
    K = kernel_size
    out_h = (H + 2 * padding - K) // stride + 1
    out_w = (W + 2 * padding - K) // stride + 1

    if padding > 0:
        x = xp.pad(x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant")

    col = xp.zeros((B, C, K, K, out_h, out_w), dtype=x.dtype)
    for kh in range(K):
        kh_max = kh + stride * out_h
        for kw in range(K):
            kw_max = kw + stride * out_w
            col[:, :, kh, kw, :, :] = x[:, :, kh:kh_max:stride, kw:kw_max:stride]

    return col.transpose(0, 4, 5, 1, 2, 3).reshape(B * out_h * out_w, -1), out_h, out_w


def _col2im(col, x_shape, kernel_size, stride=1, padding=0, xp=np):
    """Convert column matrix back to input shape."""
    B, C, H, W = x_shape
    K = kernel_size
    out_h = (H + 2 * padding - K) // stride + 1
    out_w = (W + 2 * padding - K) // stride + 1

    col = col.reshape(B, out_h, out_w, C, K, K).transpose(0, 3, 4, 5, 1, 2)
    H_pad, W_pad = H + 2 * padding, W + 2 * padding
    dx_padded = xp.zeros((B, C, H_pad, W_pad), dtype=col.dtype)
    for kh in range(K):
        kh_max = kh + stride * out_h
        for kw in range(K):
            kw_max = kw + stride * out_w
            dx_padded[:, :, kh:kh_max:stride, kw:kw_max:stride] += col[:, :, kh, kw, :, :]

    if padding > 0:
        return dx_padded[:, :, padding:padding + H, padding:padding + W]
    return dx_padded[:, :, :H, :W]


class Conv2d(Module):
    """2D convolution layer with He initialization."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, xp=np):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        self.stride = stride
        self.padding = padding
        self.xp = xp

        fan_in = in_channels * kernel_size * kernel_size
        scale = np.sqrt(2.0 / fan_in)
        w_np = (np.random.randn(out_channels, in_channels, kernel_size, kernel_size) * scale).astype(np.float32)
        self.w = xp.asarray(w_np)
        self.b = xp.zeros(out_channels, dtype=np.float32)
        self.grad_w = xp.zeros_like(self.w)
        self.grad_b = xp.zeros_like(self.b)
        self.params = [self.w, self.b]
        self.grads = [self.grad_w, self.grad_b]
        self._x = None
        self._col_cache = None

    def forward(self, x):
        self._x = x
        col_x, out_h, out_w = _im2col(x, self.kernel_size, self.stride, self.padding, xp=self.xp)
        self._col_cache = (col_x, out_h, out_w)
        col_w = self.w.reshape(self.out_channels, -1)
        out = col_x @ col_w.T + self.b
        return out.reshape(x.shape[0], out_h, out_w, self.out_channels).transpose(0, 3, 1, 2)

    def backward(self, dout):
        col_x, out_h, out_w = self._col_cache
        dout_flat = dout.transpose(0, 2, 3, 1).reshape(-1, self.out_channels)
        self.grad_b[...] = dout_flat.sum(axis=0)
        self.grad_w[...] = (dout_flat.T @ col_x).reshape(self.grad_w.shape)
        col_w = self.w.reshape(self.out_channels, -1)
        return _col2im(dout_flat @ col_w, self._x.shape, self.kernel_size, self.stride, self.padding, xp=self.xp)


class MaxPool2d(Module):
    """2D max pooling layer."""

    def __init__(self, kernel_size, stride=None, padding=0, xp=np):
        super().__init__()
        self.kernel_size = kernel_size
        self.stride = stride if stride is not None else kernel_size
        self.padding = padding
        self.xp = xp
        self._cache = None
        self._max_indices = None
        self._input_shape = None
        self._out_h = None
        self._out_w = None

    def forward(self, x):
        B, C, H, W = x.shape
        self._input_shape = x.shape
        col_x, out_h, out_w = _im2col(x, self.kernel_size, self.stride, self.padding, xp=self.xp)
        self._out_h, self._out_w = out_h, out_w
        col_x = col_x.reshape(-1, self.kernel_size * self.kernel_size)
        self._max_indices = self.xp.argmax(col_x, axis=1)
        self._cache = col_x
        return self.xp.max(col_x, axis=1).reshape(B, out_h, out_w, C).transpose(0, 3, 1, 2)

    def backward(self, dout):
        dout_flat = dout.transpose(0, 2, 3, 1).flatten()
        dcol = self.xp.zeros_like(self._cache)
        dcol[self.xp.arange(self._max_indices.size), self._max_indices] = dout_flat
        return _col2im(dcol, self._input_shape, self.kernel_size, self.stride, self.padding, xp=self.xp)


class Flatten(Module):
    """Flatten spatial dimensions to 1D per sample."""

    def forward(self, x):
        self._input_shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, dout):
        return dout.reshape(self._input_shape)


class Dropout(Module):
    """Inverted dropout regularization."""

    def __init__(self, p=0.5, xp=np):
        super().__init__()
        self.p = p
        self.xp = xp
        self._mask = None

    def forward(self, x):
        if not self.training or self.p == 0.0:
            return x
        self._mask = (self.xp.random.rand(*x.shape) > self.p).astype(x.dtype) / (1.0 - self.p)
        return x * self._mask

    def backward(self, dout):
        if not self.training or self.p == 0.0:
            return dout
        return dout * self._mask
