import numpy as np

class RoPE:
    """Pre-computes cos/sin tables up to max_seq_len. No learnable params."""
    def __init__(self, head_dim: int, max_seq_len: int, base: float = 10000.0):
        assert head_dim % 2 == 0 
        i = np.arange(0, head_dim, 2, dtype=np.float64)
        theta = base ** (-i / head_dim)
        positions = np.arange(max_seq_len, dtype=np.float64)
        angles = np.repeat(np.outer(positions, theta), 2, axis=-1)
        self.cos_cache = np.cos(angles)
        self.sin_cache = np.sin(angles)

    @staticmethod
    def _rotate_pairs(x: np.ndarray) -> np.ndarray:
        x_even = x[..., 0::2]
        x_odd = x[..., 1::2]
        out = np.empty_like(x)
        out[..., 0::2] = -x_odd
        out[..., 1::2] = x_even
        return out

    def forward(self, x: np.ndarray) -> np.ndarray:
        T = x.shape[2]
        assert T <= self.cos_cache.shape[0], f"Sequence length {T} exceeds max_seq_len {self.cos_cache.shape[0]}"
        cos = self.cos_cache[:T][None, None, :, :]
        sin = self.sin_cache[:T][None, None, :, :]
        return x * cos + self._rotate_pairs(x) * sin
    
    def backward(self, dout: np.ndarray) -> np.ndarray:
        T = dout.shape[2]
        cos = self.cos_cache[:T][None, None, :, :]
        sin = self.sin_cache[:T][None, None, :, :]
        return dout * cos - self._rotate_pairs(dout) * sin