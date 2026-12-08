import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attention import CausalSelfAttention
from src.config import GPTConfig
from src.ffn import GatedFFN
from src.layers import Embedding, Linear, RMSNorm
from src.model import GPT, cross_entropy_loss_and_grad
from src.rope import RoPE


def check_model_gradients(model, idx, targets, eps=1e-5, num_checks=10):
    rng = np.random.default_rng(0)
    model.zero_grad()
    logits = model.forward(idx)
    _, dlogits = cross_entropy_loss_and_grad(logits, targets)
    model.backward(dlogits)

    for p_idx, (param, grad) in enumerate(model.params_and_grads()):
        flat_p = param.ravel()
        flat_g = grad.ravel()
        assert np.shares_memory(flat_p, param), "Expected contiguous view for finite-difference check"
        sample_indices = rng.choice(flat_p.size, size=min(num_checks, flat_p.size), replace=False)

        for i in sample_indices:
            orig = flat_p[i]
            flat_p[i] = orig + eps
            loss_plus, _ = cross_entropy_loss_and_grad(model.forward(idx), targets)
            flat_p[i] = orig - eps
            loss_minus, _ = cross_entropy_loss_and_grad(model.forward(idx), targets)
            flat_p[i] = orig
            num_grad = (loss_plus - loss_minus) / (2 * eps)
            ana_grad = flat_g[i]
            abs_err = abs(num_grad - ana_grad)
            rel_err = abs_err / max(1e-8, abs(num_grad) + abs(ana_grad))
            assert abs_err < 1e-9 or rel_err < 1e-5, (
                f"Param {p_idx}[{i}] failed: num={num_grad:.6e}, ana={ana_grad:.6e}, abs={abs_err:.2e}, rel={rel_err:.2e}"
            )
    print("All gradient checks passed!")


def _check_input_gradient(layer, x, rng, eps=1e-5, num_checks=20):
    weights = rng.normal(size=layer.forward(x).shape)
    out = layer.forward(x)
    assert out.shape == weights.shape
    dx = layer.backward(weights)

    flat_x = x.ravel()
    flat_dx = dx.ravel()
    indices = rng.choice(flat_x.size, size=min(num_checks, flat_x.size), replace=False)
    for i in indices:
        orig = flat_x[i]
        flat_x[i] = orig + eps
        loss_plus = float(np.sum(layer.forward(x) * weights))
        flat_x[i] = orig - eps
        loss_minus = float(np.sum(layer.forward(x) * weights))
        flat_x[i] = orig
        num_grad = (loss_plus - loss_minus) / (2 * eps)
        ana_grad = flat_dx[i]
        abs_err = abs(num_grad - ana_grad)
        rel_err = abs_err / max(1e-8, abs(num_grad) + abs(ana_grad))
        assert abs_err < 1e-9 or rel_err < 1e-5, (
            f"Input grad[{i}] failed: num={num_grad:.6e}, ana={ana_grad:.6e}, abs={abs_err:.2e}, rel={rel_err:.2e}"
        )


class TestGradients(unittest.TestCase):
    def test_gpt_swiglu_gradients(self):
        rng = np.random.default_rng(1)
        cfg = GPTConfig(vocab_size=12, d_model=8, n_heads=2, n_layers=2, max_seq_len=6, activation="swiglu")
        model = GPT(cfg, seed=1)
        idx = rng.integers(0, cfg.vocab_size, size=(2, 5))
        targets = rng.integers(0, cfg.vocab_size, size=(2, 5))
        check_model_gradients(model, idx, targets, num_checks=20)

    def test_gpt_powlu_gradients(self):
        rng = np.random.default_rng(2)
        cfg = GPTConfig(vocab_size=12, d_model=8, n_heads=2, n_layers=2, max_seq_len=6, activation="powlu", powlu_m=3.0)
        model = GPT(cfg, seed=2)
        idx = rng.integers(0, cfg.vocab_size, size=(2, 5))
        targets = rng.integers(0, cfg.vocab_size, size=(2, 5))
        check_model_gradients(model, idx, targets, num_checks=20)

    def test_cross_entropy_logit_gradients(self):
        rng = np.random.default_rng(3)
        logits = rng.normal(size=(2, 4, 7))
        targets = rng.integers(0, 7, size=(2, 4))
        _, dlogits = cross_entropy_loss_and_grad(logits, targets)

        eps = 1e-5
        flat_l = logits.ravel()
        flat_g = dlogits.ravel()
        for i in range(flat_l.size):
            orig = flat_l[i]
            flat_l[i] = orig + eps
            lp, _ = cross_entropy_loss_and_grad(logits, targets)
            flat_l[i] = orig - eps
            lm, _ = cross_entropy_loss_and_grad(logits, targets)
            flat_l[i] = orig
            num_grad = (lp - lm) / (2 * eps)
            rel_err = abs(num_grad - flat_g[i]) / max(1e-8, abs(num_grad) + abs(flat_g[i]))
            self.assertLess(rel_err, 1e-6)

    def test_layer_input_gradients(self):
        rng = np.random.default_rng(4)
        _check_input_gradient(Linear(8, 6, rng), rng.normal(size=(2, 4, 8)), rng)
        _check_input_gradient(RMSNorm(8), rng.normal(size=(2, 4, 8)), rng)
        _check_input_gradient(RoPE(4, 6), rng.normal(size=(2, 2, 5, 4)), rng)
        _check_input_gradient(CausalSelfAttention(8, 2, 6, rng), rng.normal(size=(2, 5, 8)), rng)
        _check_input_gradient(GatedFFN(8, rng, activation="swiglu"), rng.normal(size=(2, 5, 8)), rng)
        _check_input_gradient(GatedFFN(8, rng, activation="powlu", powlu_m=3.0), rng.normal(size=(2, 5, 8)), rng)

    def test_embedding_duplicate_index_gradients(self):
        rng = np.random.default_rng(5)
        emb = Embedding(vocab_size=4, d_model=6, rng=rng)
        idx = np.array([[0, 0, 2], [2, 1, 0]])
        dout = rng.normal(size=(2, 3, 6))
        emb.forward(idx)
        emb.backward(dout)

        expected = np.zeros_like(emb.W)
        for b in range(idx.shape[0]):
            for t in range(idx.shape[1]):
                expected[idx[b, t]] += dout[b, t] * emb.scale
        np.testing.assert_allclose(emb.dW, expected, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
