from src.layers import Layer, Linear
from src.rope import RoPE
import numpy as np

class CausalSelfAttention(Layer):
    def __init__(self, d_model: int, n_heads: int, max_seq_len: int, rng: np.random.Generator):
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.W_q = Linear(d_model, d_model, rng)
        self.W_k = Linear(d_model, d_model, rng)
        self.W_v = Linear(d_model, d_model, rng)
        self.W_o = Linear(d_model, d_model, rng)
        self.rope = RoPE(self.head_dim, max_seq_len)
        self.mask = np.triu(np.ones((max_seq_len, max_seq_len), dtype=bool), k=1)
        self._cache = {}
    
    def _split_heads(self, x: np.ndarray) -> np.ndarray:
        B, T, C = x.shape
        return x.reshape(B, T, self.n_heads, self.head_dim).transpose(0, 2, 1, 3)
    
    def _merge_heads(self, x: np.ndarray) -> np.ndarray:
        B, H, T, D = x.shape
        return x.transpose(0, 2, 1, 3).reshape(B, T, H * D)

    def forward(self, x: np.ndarray) -> np.ndarray:
        B, T, C = x.shape
        assert T <= self.mask.shape[0], f"Sequence length {T} exceeds max_seq_len {self.mask.shape[0]}"
        Q = self.rope.forward(self._split_heads(self.W_q.forward(x)))
        K = self.rope.forward(self._split_heads(self.W_k.forward(x)))
        V = self._split_heads(self.W_v.forward(x))
        scale = 1.0 / np.sqrt(self.head_dim)
        scores = (Q @ K.transpose(0, 1, 3, 2)) * scale
        scores = np.where(self.mask[:T, :T], -np.inf, scores)
        scores_shifted = scores - np.max(scores, axis=-1, keepdims=True)
        exp_scores = np.exp(scores_shifted)
        P = exp_scores / np.sum(exp_scores, axis=-1, keepdims=True)
        O = P @ V
        out = self.W_o.forward(self._merge_heads(O))
        self._cache = {"Q": Q, "K": K, "V": V, "P": P, "scale": scale}
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        Q, K, V, P, scale = (
            self._cache["Q"], self._cache["K"], self._cache["V"],
            self._cache["P"], self._cache["scale"]
        )
        dO = self._split_heads(self.W_o.backward(dout)) 
        dP = dO @ V.transpose(0, 1, 3, 2)               
        dV = P.transpose(0, 1, 3, 2) @ dO
        dot = np.sum(dP * P, axis=-1, keepdims=True)
        dS = P * (dP - dot) * scale
        dQ_rot = dS @ K
        dK_rot = dS.transpose(0, 1, 3, 2) @ Q
        dQ = self._merge_heads(self.rope.backward(dQ_rot))
        dK = self._merge_heads(self.rope.backward(dK_rot))
        dV_merged = self._merge_heads(dV)
        return self.W_q.backward(dQ) + self.W_k.backward(dK) + self.W_v.backward(dV_merged)

    def params_and_grads(self):
        return (
            self.W_q.params_and_grads()
            + self.W_k.params_and_grads()
            + self.W_v.params_and_grads()
            + self.W_o.params_and_grads()
        )

    
