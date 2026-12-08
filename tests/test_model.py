import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.attention import CausalSelfAttention
from src.config import GPTConfig
from src.model import GPT, cross_entropy_loss_and_grad
from src.optim import AdamW
from src.rope import RoPE
from src.tokenizer import CharacterTokenizer


class TestComponents(unittest.TestCase):
    def test_config_validation(self):
        with self.assertRaises(ValueError):
            GPTConfig(d_model=10, n_heads=3)
        with self.assertRaises(ValueError):
            GPTConfig(d_model=6, n_heads=2)  
        with self.assertRaises(ValueError):
            GPTConfig(activation="relu")

    def test_tokenizer_roundtrip(self):
        text = "hello nanogpt!"
        tok = CharacterTokenizer(text)
        encoded = tok.encode(text)
        self.assertEqual(tok.decode(encoded), text)
        self.assertEqual(tok.vocab_size, len(set(text)))

    def test_causal_masking(self):
        cfg = GPTConfig(vocab_size=16, d_model=8, n_heads=2, n_layers=2, max_seq_len=8)
        model = GPT(cfg, seed=0)
        idx1 = np.array([[1, 2, 3, 4, 5]])
        idx2 = np.array([[1, 2, 3, 9, 10]])
        logits1 = model.forward(idx1)
        logits2 = model.forward(idx2)
        np.testing.assert_allclose(logits1[:, :3, :], logits2[:, :3, :], atol=1e-12)
        self.assertFalse(np.allclose(logits1[:, 3:, :], logits2[:, 3:, :]))

    def test_seq_len_guard(self):
        rng = np.random.default_rng(0)
        attn = CausalSelfAttention(d_model=8, n_heads=2, max_seq_len=4, rng=rng)
        rope = RoPE(head_dim=4, max_seq_len=4)
        with self.assertRaises(AssertionError):
            attn.forward(rng.normal(size=(1, 5, 8)))
        with self.assertRaises(AssertionError):
            rope.forward(rng.normal(size=(1, 2, 5, 4)))

    def test_adamw_updates_all_params_and_trains(self):
        text = "abcde" * 8
        tok = CharacterTokenizer(text)
        ids = np.array(tok.encode(text), dtype=np.int64)
        idx = ids[:-1][None, :16]
        targets = ids[1:][None, :16]

        cfg = GPTConfig(
            vocab_size=tok.vocab_size,
            d_model=16,
            n_heads=2,
            n_layers=2,
            max_seq_len=32,
            activation="swiglu",
        )
        model = GPT(cfg, seed=42)
        opt = AdamW(model.params_and_grads(), lr=1e-2, weight_decay=0.01)

        initial_params = [p.copy() for p, _ in model.params_and_grads()]
        losses = []
        for _ in range(15):
            model.zero_grad()
            logits = model.forward(idx)
            loss, dlogits = cross_entropy_loss_and_grad(logits, targets)
            model.backward(dlogits)
            opt.step()
            losses.append(loss)

        for p_before, (p_after, _) in zip(initial_params, model.params_and_grads()):
            self.assertTrue(np.all(np.isfinite(p_after)))
            self.assertFalse(np.allclose(p_before, p_after))

        self.assertLess(losses[-1], losses[0])

    def test_adamw_exact_formula_1d_and_2d(self):
        p2d = np.array([[1.0, -2.0], [0.5, 3.0]])
        g2d = np.array([[0.2, -0.4], [0.1, 0.3]])
        p1d = np.array([1.0, -1.0])
        g1d = np.array([-0.5, 0.25])

        opt = AdamW([(p2d, g2d), (p1d, g1d)], lr=0.1, betas=(0.9, 0.99), eps=1e-8, weight_decay=0.05, max_grad_norm=10.0)
        opt.step()

       
        m2d = 0.1 * g2d
        v2d = 0.01 * (g2d ** 2)
        m_hat_2d = m2d / (1.0 - 0.9)
        v_hat_2d = v2d / (1.0 - 0.99)
        expected_2d = np.array([[1.0, -2.0], [0.5, 3.0]]) * (1.0 - 0.1 * 0.05) - 0.1 * m_hat_2d / (np.sqrt(v_hat_2d) + 1e-8)

        m1d = 0.1 * g1d
        v1d = 0.01 * (g1d ** 2)
        m_hat_1d = m1d / (1.0 - 0.9)
        v_hat_1d = v1d / (1.0 - 0.99)
        
        expected_1d = np.array([1.0, -1.0]) - 0.1 * m_hat_1d / (np.sqrt(v_hat_1d) + 1e-8)

        np.testing.assert_allclose(p2d, expected_2d, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(p1d, expected_1d, rtol=1e-12, atol=1e-12)


if __name__ == "__main__":
    unittest.main()
