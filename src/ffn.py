from src.layers import Linear, Layer
import numpy as np

def _sigmoid(x: np.ndarray) -> np.ndarray:
    pos = x >= 0
    z = np.exp(np.where(pos, -x, x))
    return np.where(pos, 1.0 / (1.0 + z), z / (1.0 + z))

class GatedFFN(Layer):
    def __init__(
        self, 
        d_model: int, 
        rng: np.random.Generator, 
        activation: str = "swiglu", 
        powlu_m: float = 3.0
        ):
        if activation not in ("swiglu", "powlu"):
            raise ValueError(f"Unknown: {activation}")
        d_ff = int((2/3) * 4 * d_model)
        self.W_gate = Linear(d_model, d_ff, rng)
        self.W_val = Linear(d_model, d_ff, rng)
        self.W_out = Linear(d_ff, d_model, rng)
        self.activation = activation
        self.m = powlu_m
        self._cache = {}

    def _act_forward(self, a: np.ndarray):
        sig = _sigmoid(a)
        if self.activation == "swiglu":
            return a * sig, sig
        elif self.activation == "powlu":
            pos = a > 1e-12
            a_safe = np.where(pos, a, 1.0)
            p = self.m / (np.sqrt(a_safe) + 1.0)
            f_pos = (a_safe ** p) * sig
            f_neg = a * sig
            return np.where(pos, f_pos, f_neg), sig
        raise ValueError(f"Unknown: {self.activation}")

    def _act_backward(self, a: np.ndarray, gate: np.ndarray, sig: np.ndarray) -> np.ndarray:
        silu_grad = sig * (1.0 + a * (1.0-sig))
        if self.activation == "swiglu":
            return silu_grad
        elif self.activation == "powlu":
            pos = a > 1e-12
            a_safe = np.where(pos, a, 1.0)
            sq = np.sqrt(a_safe)
            term = (self.m / (a_safe * (sq + 1.0))) * (1.0 - (sq * np.log(a_safe)) / (2.0 * (sq + 1.0)))
            pos_grad = gate * (term + (1.0 - sig))
            return np.where(pos, pos_grad, silu_grad)
        raise ValueError(f"Unknown: {self.activation}")
    
    def forward(self, x: np.ndarray) -> np.ndarray:
        a = self.W_gate.forward(x)
        b = self.W_val.forward(x)
        gate, sig = self._act_forward(a)
        h = gate * b
        out = self.W_out.forward(h)
        self._cache = {"a": a, "b": b, "gate": gate, "sig": sig}
        return out

    def backward(self, dout: np.ndarray) -> np.ndarray:
        a, b, gate, sig = self._cache["a"], self._cache["b"], self._cache["gate"], self._cache["sig"]
        dh = self.W_out.backward(dout)
        db = dh * gate
        dgate = dh * b
        da = dgate * self._act_backward(a, gate, sig)
        return self.W_gate.backward(da) + self.W_val.backward(db)

    def params_and_grads(self):
        return (
            self.W_gate.params_and_grads()
            + self.W_val.params_and_grads()
            + self.W_out.params_and_grads()
        )

