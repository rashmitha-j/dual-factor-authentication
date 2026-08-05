

from __future__ import annotations
import numpy as np
from scipy.ndimage import convolve


# ── Helpers ──────────────────────────────────────────────────────────

def _he_init(shape: tuple) -> np.ndarray:
    """He (Kaiming) normal initialisation for ReLU networks."""
    fan_in = np.prod(shape[1:]) if len(shape) > 1 else shape[0]
    return np.random.randn(*shape).astype(np.float32) * np.sqrt(2.0 / fan_in)


def _zeros(*shape) -> np.ndarray:
    return np.zeros(shape, dtype=np.float32)


# ── Conv2D ────────────────────────────────────────────────────────────

class Conv2D:
    """
    2-D convolutional layer.

    Parameters
    ----------
    in_channels, out_channels : int
    kernel_size : int  (square kernel assumed)
    stride : int
    padding : int  (zero-padding added to each side)
    """

    def __init__(self, in_channels: int, out_channels: int,
                 kernel_size: int = 3, stride: int = 1, padding: int = 1):
        self.in_channels  = in_channels
        self.out_channels = out_channels
        self.kernel_size  = kernel_size
        self.stride       = stride
        self.padding      = padding

        # Weight shape: (out_C, in_C, kH, kW)
        self.W = _he_init((out_channels, in_channels, kernel_size, kernel_size))
        self.b = _zeros(out_channels)

        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._cache = None

    @property
    def params(self):  return {"W": self.W, "b": self.b}

    @property
    def grads(self):   return {"W": self.dW, "b": self.db}

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        """
        x : (batch, C_in, H, W)  or  (C_in, H, W) for single sample
        """
        single = x.ndim == 3
        if single:
            x = x[np.newaxis]  # add batch dim

        N, C, H, W = x.shape
        p, s, k = self.padding, self.stride, self.kernel_size

        # Pad
        x_pad = np.pad(x, ((0,0),(0,0),(p,p),(p,p)), mode='constant')

        H_out = (H + 2*p - k) // s + 1
        W_out = (W + 2*p - k) // s + 1

        # im2col for efficiency
        col = self._im2col(x_pad, k, s, H_out, W_out)  # (N, C*k*k, H_out*W_out)
        W_col = self.W.reshape(self.out_channels, -1)   # (out_C, C*k*k)

        out = (W_col @ col).reshape(N, self.out_channels, H_out, W_out)
        out += self.b[np.newaxis, :, np.newaxis, np.newaxis]

        self._cache = (x_pad, col, x.shape)
        return out[0] if single else out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        single = dout.ndim == 3
        if single:
            dout = dout[np.newaxis]

        x_pad, col, x_shape = self._cache
        N, C, H, W = x_shape
        p, s, k = self.padding, self.stride, self.kernel_size
        H_out, W_out = dout.shape[2], dout.shape[3]

        dout_r = dout.reshape(N, self.out_channels, -1)
        W_col  = self.W.reshape(self.out_channels, -1)

        # Grad w.r.t. weights
        dcol   = W_col.T @ dout_r                      # (N, C*k*k, H_out*W_out)
        self.dW = (dout_r @ col.transpose(0,2,1)).sum(0).reshape(self.W.shape)
        self.db = dout.sum(axis=(0,2,3))

        # Grad w.r.t. input
        dx_pad = self._col2im(dcol, x_pad.shape, k, s, H_out, W_out)
        dx = dx_pad[:, :, p:p+H, p:p+W]

        return dx[0] if single else dx

    # ── im2col / col2im ──────────────────────────────────────────────

    @staticmethod
    def _im2col(x_pad, k, s, H_out, W_out):
        N, C, _, _ = x_pad.shape
        col = np.zeros((N, C * k * k, H_out * W_out), dtype=np.float32)
        idx = 0
        for i in range(H_out):
            for j in range(W_out):
                patch = x_pad[:, :, i*s:i*s+k, j*s:j*s+k]
                col[:, :, idx] = patch.reshape(N, -1)
                idx += 1
        return col

    @staticmethod
    def _col2im(dcol, pad_shape, k, s, H_out, W_out):
        N, C, pH, pW = pad_shape
        dx_pad = np.zeros((N, C, pH, pW), dtype=np.float32)
        idx = 0
        for i in range(H_out):
            for j in range(W_out):
                dx_pad[:, :, i*s:i*s+k, j*s:j*s+k] += \
                    dcol[:, :, idx].reshape(N, C, k, k)
                idx += 1
        return dx_pad


# ── BatchNorm2D ────────────────────────────────────────────────────────

class BatchNorm2D:
    """Per-channel batch normalisation (spatial)."""

    def __init__(self, num_features: int, eps: float = 1e-5, momentum: float = 0.1):
        self.eps      = eps
        self.momentum = momentum
        self.gamma = np.ones(num_features,  dtype=np.float32)
        self.beta  = np.zeros(num_features, dtype=np.float32)
        self.dgamma = np.zeros_like(self.gamma)
        self.dbeta  = np.zeros_like(self.beta)
        # Running stats (for inference)
        self.running_mean = np.zeros(num_features, dtype=np.float32)
        self.running_var  = np.ones(num_features,  dtype=np.float32)
        self._cache = None

    @property
    def params(self): return {"gamma": self.gamma, "beta": self.beta,
                               "running_mean": self.running_mean,
                               "running_var":  self.running_var}
    @property
    def grads(self):  return {"gamma": self.dgamma, "beta": self.dbeta}

    def forward(self, x: np.ndarray, training: bool = True) -> np.ndarray:
        single = x.ndim == 3
        if single: x = x[np.newaxis]
        N, C, H, W = x.shape
        g = self.gamma[np.newaxis, :, np.newaxis, np.newaxis]
        b = self.beta[ np.newaxis, :, np.newaxis, np.newaxis]

        if training:
            mean = x.mean(axis=(0, 2, 3), keepdims=True)
            var  = x.var( axis=(0, 2, 3), keepdims=True)
            xn   = (x - mean) / np.sqrt(var + self.eps)
            self._cache = (x, xn, mean, var)
            # Update running stats
            self.running_mean = (1 - self.momentum) * self.running_mean + \
                                 self.momentum * mean.squeeze()
            self.running_var  = (1 - self.momentum) * self.running_var  + \
                                 self.momentum * var.squeeze()
        else:
            mean = self.running_mean[np.newaxis, :, np.newaxis, np.newaxis]
            var  = self.running_var[ np.newaxis, :, np.newaxis, np.newaxis]
            xn   = (x - mean) / np.sqrt(var + self.eps)

        out = g * xn + b
        return out[0] if single else out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        single = dout.ndim == 3
        if single: dout = dout[np.newaxis]
        x, xn, mean, var = self._cache
        N, C, H, W = x.shape
        m = N * H * W
        g = self.gamma[np.newaxis, :, np.newaxis, np.newaxis]

        self.dgamma = (dout * xn).sum(axis=(0, 2, 3))
        self.dbeta  =  dout.sum( axis=(0, 2, 3))

        dxn  = dout * g
        dvar = (dxn * (x - mean) * -0.5 * (var + self.eps)**-1.5).sum(axis=(0,2,3), keepdims=True)
        dmean = (dxn * -1 / np.sqrt(var + self.eps)).sum(axis=(0,2,3), keepdims=True) \
                + dvar * (-2 * (x - mean)).mean(axis=(0,2,3), keepdims=True)
        dx = dxn / np.sqrt(var + self.eps) + dvar * 2*(x-mean)/m + dmean/m

        return dx[0] if single else dx


# ── Activation & pooling ──────────────────────────────────────────────

class ReLU:
    def __init__(self):  self._mask = None

    def forward(self, x, training=True):
        self._mask = (x > 0)
        return x * self._mask

    def backward(self, dout):
        return dout * self._mask

    params = {}; grads = {}


class MaxPool2D:
    """2×2 max pooling with stride 2."""

    def __init__(self, pool_size: int = 2):
        self.pool_size = pool_size
        self._cache = None

    def forward(self, x, training=True):
        single = x.ndim == 3
        if single: x = x[np.newaxis]
        N, C, H, W = x.shape
        p = self.pool_size
        H2, W2 = H // p, W // p
        x_c = x[:, :, :H2*p, :W2*p].reshape(N, C, H2, p, W2, p)
        out  = x_c.max(axis=(3, 5))
        self._cache = (x, out, x_c)
        out_ = out[0] if single else out
        return out_

    def backward(self, dout):
        single = dout.ndim == 3
        if single: dout = dout[np.newaxis]
        x, out, x_c = self._cache
        N, C, H, W = x.shape
        p = self.pool_size
        H2, W2 = H // p, W // p
        # Broadcast grad to max positions only
        mask = (x_c == out[:, :, :, np.newaxis, :, np.newaxis])
        dx_c = dout[:, :, :, np.newaxis, :, np.newaxis] * mask
        # Normalise if multiple maxima
        counts = mask.sum(axis=(3,5), keepdims=True)
        dx_c = dx_c / np.maximum(counts, 1)
        dx = dx_c.reshape(N, C, H2*p, W2*p)
        dx_full = np.zeros_like(x)
        dx_full[:, :, :H2*p, :W2*p] = dx
        return dx_full[0] if single else dx_full

    params = {}; grads = {}


class Dropout:
    def __init__(self, p: float = 0.5):
        self.p = p
        self._mask = None

    def forward(self, x, training=True):
        if not training or self.p == 0:
            return x
        self._mask = (np.random.rand(*x.shape) > self.p).astype(np.float32)
        return x * self._mask / (1.0 - self.p)

    def backward(self, dout):
        if self._mask is None:
            return dout
        return dout * self._mask / (1.0 - self.p)

    params = {}; grads = {}


class Flatten:
    def __init__(self): self._shape = None

    def forward(self, x, training=True):
        self._shape = x.shape
        return x.reshape(x.shape[0], -1) if x.ndim > 2 else x.reshape(1, -1)

    def backward(self, dout):
        return dout.reshape(self._shape)

    params = {}; grads = {}


class Dense:
    """Fully-connected linear layer."""

    def __init__(self, in_features: int, out_features: int):
        self.W  = _he_init((in_features, out_features))
        self.b  = _zeros(out_features)
        self.dW = np.zeros_like(self.W)
        self.db = np.zeros_like(self.b)
        self._x = None

    @property
    def params(self): return {"W": self.W, "b": self.b}
    @property
    def grads(self):  return {"W": self.dW, "b": self.db}

    def forward(self, x, training=True):
        self._x = x
        return x @ self.W + self.b

    def backward(self, dout):
        self.dW = self._x.T @ dout
        self.db = dout.sum(axis=0)
        return dout @ self.W.T


# ── Loss ─────────────────────────────────────────────────────────────

def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)


def cross_entropy_loss(logits: np.ndarray, labels: np.ndarray):
    """
    logits : (N, C) raw scores
    labels : (N,)  integer class indices
    Returns scalar loss and gradient w.r.t. logits.
    """
    N = logits.shape[0]
    probs = softmax(logits)
    log_p = -np.log(probs[np.arange(N), labels] + 1e-9)
    loss  = log_p.mean()
    # Gradient
    dlogits = probs.copy()
    dlogits[np.arange(N), labels] -= 1
    dlogits /= N
    return loss, dlogits
