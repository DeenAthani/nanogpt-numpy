import numpy as np

class Layer:
    def forward(self, *args, **kwargs):
        raise NotImplementedError
    
    def backward(self, dout):
        raise NotImplementedError
    
    def params_and_grads(self):
        """Yields (param_array, grad_array) tuples for optimizer."""
        return []

class Linear(Layer):
    def __init__(self, in_dim: int, out_dim: int, rng: np.random.Generator):
        scale = 1.0 / np.sqrt(in_dim) # Scale for random Gaussian weights
        self.W = rng.normal(0.0, scale, size=(in_dim, out_dim)).astype(np.float64)
        self.dW = np.zeros_like(self.W)
        self._x_shape = None
        self._x_2d = None
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        self._x_shape = x.shape
        self._x_2d = x.reshape(-1, x.shape[-1])
        out = self._x_2d @ self.W
        return out.reshape(*x.shape[:-1], self.W.shape[1])

    def backward(self, dout: np.ndarray) -> np.ndarray:
        dout_2d = dout.reshape(-1, dout.shape[-1])
        self.dW += self._x_2d.T @ dout_2d
        dx_2d = dout_2d @ self.W.T
        return dx_2d.reshape(self._x_shape)

    def params_and_grads(self):
        return [(self.W, self.dW)]

class Embedding(Layer):
    def __init__(self, vocab_size: int, d_model: int, rng: np.random.Generator):
        self.W = rng.normal(0.0, 0.02, size=(vocab_size, d_model)).astype(np.float64)
        self.dW = np.zeros_like(self.W)
        self.scale = np.sqrt(d_model)
        self._idx = None

    def forward(self, idx: np.ndarray) -> np.ndarray:
        self._idx = np.asarray(idx)
        return self.W[self._idx] * self.scale

    def backward(self, dout: np.ndarray) -> None:
        np.add.at(self.dW, self._idx, dout * self.scale)
        return None

    def params_and_grads(self):
        return [(self.W, self.dW)]

class RMSNorm(Layer):
    def __init__(self, d_model: int, eps: float = 1e-6):
        self.g = np.ones(d_model, dtype=np.float64)
        self.dg = np.zeros_like(self.g)
        self.eps = eps
        self._x_hat = None
        self._inv_rms = None

    def forward(self, x: np.ndarray) -> np.ndarray:
        mean_sq = np.mean(x * x, axis=-1, keepdims=True)
        self._inv_rms = 1.0 / np.sqrt(mean_sq + self.eps)
        self._x_hat = x * self._inv_rms
        return self._x_hat * self.g
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        reduce_axes = tuple(range(dout.ndim - 1))
        self.dg += np.sum(dout * self._x_hat, axis=reduce_axes)
        dx_hat = dout * self.g
        mean_term = np.mean(dx_hat * self._x_hat, axis=-1, keepdims=True)
        return self._inv_rms * (dx_hat - self._x_hat * mean_term)

    def params_and_grads(self):
        return [(self.g, self.dg)]

