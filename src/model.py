from src.layers import Layer, Embedding, RMSNorm
from src.attention import CausalSelfAttention
from src.ffn import GatedFFN
import numpy as np

class TransformerBlock(Layer):
    def __init__(self, cfg, rng: np.random.Generator):
        self.norm1 = RMSNorm(cfg.d_model)
        self.attn = CausalSelfAttention(cfg.d_model, cfg.n_heads, cfg.max_seq_len, rng)
        self.norm2 = RMSNorm(cfg.d_model)
        self.ffn = GatedFFN(
            cfg.d_model,
            rng,
            activation=cfg.activation,
            powlu_m=getattr(cfg, "powlu_m", 3.0),
        )

    def forward(self, x: np.ndarray) -> np.ndarray:
        x = x + self.attn.forward(self.norm1.forward(x))
        x = x + self.ffn.forward(self.norm2.forward(x))
        return x

    def backward(self, dout: np.ndarray) -> np.ndarray:
        dout = dout + self.norm2.backward(self.ffn.backward(dout))
        dout = dout + self.norm1.backward(self.attn.backward(dout))
        return dout

    def params_and_grads(self):
        return (
            self.norm1.params_and_grads()
            + self.attn.params_and_grads()
            + self.norm2.params_and_grads()
            + self.ffn.params_and_grads()
        )

class GPT(Layer):
    def __init__(self, cfg, seed: int = 42):
        rng = np.random.default_rng(seed)
        self.cfg = cfg
        self.embed = Embedding(cfg.vocab_size, cfg.d_model, rng)
        self.blocks = [TransformerBlock(cfg, rng) for _ in range(cfg.n_layers)]
        self.final_norm = RMSNorm(cfg.d_model)
        self._x_final = None
    
    def forward(self, idx: np.ndarray) -> np.ndarray:
        x = self.embed.forward(idx)
        for block in self.blocks:
            x = block.forward(x)
        x = self.final_norm.forward(x)
        self._x_final = x
        return x @ self.embed.W.T

    def backward(self, dlogits: np.ndarray) -> None:
        B, T, V = dlogits.shape
        dlogits_2d = dlogits.reshape(-1, V)
        x_2d = self._x_final.reshape(-1, self.cfg.d_model)
        self.embed.dW += dlogits_2d.T @ x_2d
        dx = (dlogits_2d @ self.embed.W).reshape(B, T, self.cfg.d_model)
        dx = self.final_norm.backward(dx)
        for block in reversed(self.blocks):
            dx = block.backward(dx)
        self.embed.backward(dx)
    
    def params_and_grads(self):
        pgs = self.embed.params_and_grads()
        for block in self.blocks:
            pgs += block.params_and_grads()
        pgs += self.final_norm.params_and_grads()
        return pgs

    def zero_grad(self):
        for _, grad in self.params_and_grads():
            grad.fill(0.0)

def cross_entropy_loss_and_grad(logits: np.ndarray, targets: np.ndarray):
    B, T, V = logits.shape
    N = B * T
    logits_2d = logits.reshape(N, V)
    targets_1d = targets.reshape(N)
    
    shifted = logits_2d - np.max(logits_2d, axis=-1, keepdims=True)
    log_sum_exp = np.log(np.sum(np.exp(shifted), axis=-1, keepdims=True))
    log_probs = shifted - log_sum_exp
    loss = -np.mean(log_probs[np.arange(N), targets_1d])

    dlogits = np.exp(log_probs)
    dlogits[np.arange(N), targets_1d] -= 1.0
    dlogits /= N
    return float(loss), dlogits.reshape(B, T, V)




