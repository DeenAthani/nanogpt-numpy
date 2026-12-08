from dataclasses import dataclass


@dataclass
class GPTConfig:
    vocab_size: int = 256
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    max_seq_len: int = 128
    activation: str = "swiglu"
    powlu_m: float = 3.0

    def __post_init__(self):
        if self.vocab_size <= 0:
            raise ValueError(f"vocab_size must be positive, got {self.vocab_size}")
        if self.d_model <= 0 or self.n_heads <= 0 or self.n_layers <= 0 or self.max_seq_len <= 0:
            raise ValueError("Model dimensions, layers, and max_seq_len must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError(f"d_model ({self.d_model}) must be divisible by n_heads ({self.n_heads})")
        head_dim = self.d_model // self.n_heads
        if head_dim % 2 != 0:
            raise ValueError(f"head_dim ({head_dim}) must be even for RoPE")
        if self.activation not in ("swiglu", "powlu"):
            raise ValueError(f"Unknown activation: {self.activation!r}")
