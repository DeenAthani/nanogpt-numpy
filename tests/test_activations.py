import sys
from pathlib import Path
import unittest
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import GPTConfig
from src.ffn import GatedFFN, _sigmoid
from src.model import GPT, cross_entropy_loss_and_grad
from src.optim import AdamW


class TestSwiGLUVsPowLU(unittest.TestCase):
    def test_powlu_gradient_across_m_and_branches(self):
        rng = np.random.default_rng(10)
        for m_val in (1.5, 3.0, 4.5):
            ffn = GatedFFN(d_model=8, rng=rng, activation="powlu", powlu_m=m_val)
            x = rng.normal(loc=0.0, scale=2.0, size=(2, 5, 8))
            a_init = ffn.W_gate.forward(x)
            self.assertTrue(np.any(a_init > 1e-12))
            self.assertTrue(np.any(a_init <= 1e-12))

            weights = rng.normal(size=ffn.forward(x).shape)
            ffn.W_gate.dW.fill(0.0)
            ffn.W_val.dW.fill(0.0)
            ffn.W_out.dW.fill(0.0)
            dx = ffn.backward(weights)
            eps = 1e-5
            flat_x = x.ravel()
            flat_dx = dx.ravel()

            for i in rng.choice(flat_x.size, size=20, replace=False):
                orig = flat_x[i]
                flat_x[i] = orig + eps
                lp = float(np.sum(ffn.forward(x) * weights))
                flat_x[i] = orig - eps
                lm = float(np.sum(ffn.forward(x) * weights))
                flat_x[i] = orig
                ng = (lp - lm) / (2 * eps)
                abs_err = abs(ng - flat_dx[i])
                rel_err = abs_err / max(1e-8, abs(ng) + abs(flat_dx[i]))
                self.assertTrue(abs_err < 1e-9 or rel_err < 1e-5)

            for param, grad in ffn.params_and_grads():
                flat_p = param.ravel()
                flat_g = grad.ravel()
                for i in rng.choice(flat_p.size, size=min(15, flat_p.size), replace=False):
                    orig = flat_p[i]
                    flat_p[i] = orig + eps
                    lp = float(np.sum(ffn.forward(x) * weights))
                    flat_p[i] = orig - eps
                    lm = float(np.sum(ffn.forward(x) * weights))
                    flat_p[i] = orig
                    ng = (lp - lm) / (2 * eps)
                    abs_err = abs(ng - flat_g[i])
                    rel_err = abs_err / max(1e-8, abs(ng) + abs(flat_g[i]))
                    self.assertTrue(abs_err < 1e-9 or rel_err < 1e-5)

    def test_powlu_boundary_and_negative_parity_with_swiglu(self):
        rng = np.random.default_rng(11)
        swiglu = GatedFFN(d_model=6, rng=rng, activation="swiglu")
        powlu = GatedFFN(d_model=6, rng=rng, activation="powlu", powlu_m=3.0)
        a_neg = np.array([-1000.0, -5.0, -1e-6, 0.0, 1e-12])
        g_swi, s_swi = swiglu._act_forward(a_neg)
        g_pow, s_pow = powlu._act_forward(a_neg)
        np.testing.assert_allclose(g_pow, g_swi, rtol=1e-12, atol=1e-12)
        np.testing.assert_allclose(s_pow, s_swi, rtol=1e-12, atol=1e-12)
        a_edge = np.array([-1e3, -1e-9, 0.0, 1e-12, 2e-12, 1e-6, 1.0, 100.0, 1e3])
        g_edge, sig_edge = powlu._act_forward(a_edge)
        da_edge = powlu._act_backward(a_edge, g_edge, sig_edge)
        self.assertTrue(np.all(np.isfinite(g_edge)))
        self.assertTrue(np.all(np.isfinite(da_edge)))
        self.assertLess(abs(g_edge[2] - g_edge[4]), 1e-12)

    def test_powlu_suppresses_large_gate_amplification(self):
        rng = np.random.default_rng(12)
        swiglu = GatedFFN(d_model=8, rng=rng, activation="swiglu")
        powlu = GatedFFN(d_model=8, rng=rng, activation="powlu", powlu_m=3.0)

        a_mod = np.array([2.0, 3.0])
        g_swi_mod, _ = swiglu._act_forward(a_mod)
        g_pow_mod, _ = powlu._act_forward(a_mod)
        self.assertTrue(np.all(g_pow_mod > g_swi_mod))

        a_large = np.array([20.0, 100.0, 1000.0])
        g_swi_lg, _ = swiglu._act_forward(a_large)
        g_pow_lg, _ = powlu._act_forward(a_large)
        self.assertTrue(np.all(g_pow_lg < g_swi_lg))
        self.assertGreater(g_pow_lg[0], g_pow_lg[1])
        self.assertGreater(g_pow_lg[1], g_pow_lg[2])
        self.assertAlmostEqual(float(g_pow_lg[2]), float(1000.0 ** (3.0 / (np.sqrt(1000.0) + 1.0)) * _sigmoid(np.array([1000.0]))[0]), places=10)

    def test_swiglu_vs_powlu_training_and_activation_norm(self):
        rng = np.random.default_rng(13)
        seq = np.tile(np.arange(8), 4)
        idx = seq[:-1][None, :16]
        targets = seq[1:][None, :16]

        results = {}
        for act in ("swiglu", "powlu"):
            cfg = GPTConfig(vocab_size=8, d_model=16, n_heads=2, n_layers=2, max_seq_len=16, activation=act, powlu_m=3.0)
            model = GPT(cfg, seed=42)
            opt = AdamW(model.params_and_grads(), lr=2e-2, weight_decay=0.01)
            losses = []
            peak_h = 0.0
            for _ in range(40):
                model.zero_grad()
                logits = model.forward(idx)
                for blk in model.blocks:
                    h = blk.ffn._cache["gate"] * blk.ffn._cache["b"]
                    peak_h = max(peak_h, float(np.max(np.abs(h))))
                loss, dl = cross_entropy_loss_and_grad(logits, targets)
                model.backward(dl)
                opt.step()
                losses.append(loss)
            results[act] = (losses[0], losses[-1], peak_h)
            self.assertTrue(np.isfinite(losses[-1]))
            self.assertLess(losses[-1], losses[0] * 0.25)

        self.assertLess(results["powlu"][2], results["swiglu"][2])
        _ = rng 


if __name__ == "__main__":
    unittest.main()
