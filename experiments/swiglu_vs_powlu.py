import difflib
import inspect
import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import GPTConfig
from src.ffn import GatedFFN
from src.model import GPT, cross_entropy_loss_and_grad
from src.optim import AdamW
from src.tokenizer import CharacterTokenizer


def count_params(model: GPT) -> int:
    return sum(p.size for p, _ in model.params_and_grads())


def get_batch(arr: np.ndarray, rng: np.random.Generator, batch_size: int, seq_len: int):
    starts = rng.integers(0, len(arr) - seq_len - 1, size=batch_size)
    x = np.stack([arr[s : s + seq_len] for s in starts])
    y = np.stack([arr[s + 1 : s + seq_len + 1] for s in starts])
    return x, y


def eval_lm_loss(model: GPT, arr: np.ndarray, seq_len: int, batch_size: int = 16, n_batches: int = 20) -> float:
    erng = np.random.default_rng(999)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(arr, erng, batch_size, seq_len)
        loss, _ = cross_entropy_loss_and_grad(model.forward(x), y)
        losses.append(loss)
    return float(np.mean(losses))


def run_lm_trial(
    train_data: np.ndarray,
    val_data: np.ndarray,
    vocab_size: int,
    activation: str,
    powlu_m: float,
    d_model: int,
    n_heads: int,
    n_layers: int,
    seq_len: int,
    steps: int,
    lr: float,
    seed: int,
    batch_size: int = 16,
    max_grad_norm: float | None = 1.0,
):
    cfg = GPTConfig(
        vocab_size=vocab_size,
        d_model=d_model,
        n_heads=n_heads,
        n_layers=n_layers,
        max_seq_len=seq_len,
        activation=activation,
        powlu_m=powlu_m,
    )
    model = GPT(cfg, seed=seed)
    opt = AdamW(model.params_and_grads(), lr=lr, weight_decay=0.01, max_grad_norm=max_grad_norm)
    brng = np.random.default_rng(seed)

    peak_h = 0.0
    peak_gnorm = 0.0
    step_losses = []
    t0 = time.perf_counter()

    for _ in range(steps):
        x, y = get_batch(train_data, brng, batch_size, seq_len)
        model.zero_grad()
        logits = model.forward(x)
        for blk in model.blocks:
            h = blk.ffn._cache["gate"] * blk.ffn._cache["b"]
            peak_h = max(peak_h, float(np.max(np.abs(h))))
        loss, dlogits = cross_entropy_loss_and_grad(logits, y)
        step_losses.append(loss)
        model.backward(dlogits)
        gnorm = float(np.sqrt(sum(np.sum(g * g) for _, g in model.params_and_grads())))
        peak_gnorm = max(peak_gnorm, gnorm)
        opt.step()

    elapsed = time.perf_counter() - t0
    train_loss = eval_lm_loss(model, train_data, seq_len)
    val_loss = eval_lm_loss(model, val_data, seq_len)
    return {
        "params": count_params(model),
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_bpc": val_loss / np.log(2.0),
        "peak_h": peak_h,
        "peak_gnorm": peak_gnorm,
        "max_step_loss": float(np.max(step_losses)),
        "ms_per_step": (elapsed / steps) * 1000.0,
    }


def experiment_1_gate_envelope():
    print("\n=== Experiment 1: Scalar Gate Profile & Peak Amplification ===")
    rng = np.random.default_rng(0)
    a_vals = np.array([-5.0, -1.0, 0.0, 0.5, 1.0, 2.0, 4.0, 10.0, 20.0, 100.0, 1000.0])
    grid = np.linspace(1e-6, 1000.0, 200000)

    configs = [("swiglu", 3.0), ("powlu", 1.5), ("powlu", 3.0), ("powlu", 4.5)]
    for act, m_val in configs:
        ffn = GatedFFN(d_model=8, rng=rng, activation=act, powlu_m=m_val)
        g, sig = ffn._act_forward(a_vals)
        dg = ffn._act_backward(a_vals, g, sig)
        g_grid, _ = ffn._act_forward(grid)
        peak_idx = int(np.argmax(g_grid))
        print(
            f"{act:6s} (m={m_val:.1f}) | grid max gate={g_grid[peak_idx]:.4f} at a={grid[peak_idx]:.3f} | "
            + " ".join(f"g({a:g})={val:.4f}" for a, val in zip(a_vals, g))
        )
        print(
            f"{'':15s} | "
            + " ".join(f"g'({a:g})={val:.4f}" for a, val in zip(a_vals, dg))
        )


def experiment_2_multiseed_lm(train_data: np.ndarray, val_data: np.ndarray, vocab_size: int):
    print("\n=== Experiment 2: 5-Seed Character LM (difflib, d=48, L=3, T=48, 600 steps, lr=3e-3) ===")
    variants = [("swiglu", 3.0), ("powlu", 1.5), ("powlu", 3.0), ("powlu", 4.5)]
    seeds = [0, 1, 2, 3, 4]

    for act, m_val in variants:
        runs = [
            run_lm_trial(
                train_data,
                val_data,
                vocab_size,
                activation=act,
                powlu_m=m_val,
                d_model=48,
                n_heads=4,
                n_layers=3,
                seq_len=48,
                steps=600,
                lr=3e-3,
                seed=s,
            )
            for s in seeds
        ]
        tr = [r["train_loss"] for r in runs]
        vl = [r["val_loss"] for r in runs]
        bpc = [r["val_bpc"] for r in runs]
        ph = [r["peak_h"] for r in runs]
        pg = [r["peak_gnorm"] for r in runs]
        ms = [r["ms_per_step"] for r in runs]
        print(
            f"{act:6s} m={m_val:.1f} params={runs[0]['params']} | "
            f"train={np.mean(tr):.4f}+/-{np.std(tr):.4f} | "
            f"val={np.mean(vl):.4f}+/-{np.std(vl):.4f} | "
            f"bpc={np.mean(bpc):.4f}+/-{np.std(bpc):.4f} | "
            f"max|h|={np.mean(ph):.2f}+/-{np.std(ph):.2f} | "
            f"max||g||={np.mean(pg):.3f}+/-{np.std(pg):.3f} | "
            f"{np.mean(ms):.2f} ms/step"
        )


def experiment_3_lr_and_clipping_stress(train_data: np.ndarray, val_data: np.ndarray, vocab_size: int):
    print("\n=== Experiment 3A: LR Sensitivity Sweep (d=32, L=2, T=32, 400 steps, 3 seeds, clipped) ===")
    variants = [("swiglu", 3.0), ("powlu", 1.5), ("powlu", 3.0), ("powlu", 4.5)]
    for lr in [3e-3, 1e-2, 2e-2, 3e-2]:
        for act, m_val in variants:
            runs = [
                run_lm_trial(
                    train_data,
                    val_data,
                    vocab_size,
                    activation=act,
                    powlu_m=m_val,
                    d_model=32,
                    n_heads=4,
                    n_layers=2,
                    seq_len=32,
                    steps=400,
                    lr=lr,
                    seed=s,
                    max_grad_norm=1.0,
                )
                for s in (0, 1, 2)
            ]
            vl = [r["val_loss"] for r in runs]
            ph = [r["peak_h"] for r in runs]
            pg = [r["peak_gnorm"] for r in runs]
            print(
                f"lr={lr:<5.3f} {act:6s} m={m_val:.1f} | "
                f"val={np.mean(vl):.4f}+/-{np.std(vl):.4f} | "
                f"max|h|={np.mean(ph):.2f}+/-{np.std(ph):.2f} | "
                f"max||g||={np.mean(pg):.3f}"
            )

    print("\n=== Experiment 3B: Unclipped High-LR Stress (d=32, L=4, T=32, 400 steps, lr=2e-2, 3 seeds) ===")
    for clip in (1.0, None):
        for act, m_val in [("swiglu", 3.0), ("powlu", 1.5), ("powlu", 3.0)]:
            runs = [
                run_lm_trial(
                    train_data,
                    val_data,
                    vocab_size,
                    activation=act,
                    powlu_m=m_val,
                    d_model=32,
                    n_heads=4,
                    n_layers=4,
                    seq_len=32,
                    steps=400,
                    lr=2e-2,
                    seed=s,
                    max_grad_norm=clip,
                )
                for s in (0, 1, 2)
            ]
            vl = [r["val_loss"] for r in runs]
            ph = [r["peak_h"] for r in runs]
            pg = [r["peak_gnorm"] for r in runs]
            ml = [r["max_step_loss"] for r in runs]
            print(
                f"clip={str(clip):<4} {act:6s} m={m_val:.1f} | "
                f"val={np.mean(vl):.4f}+/-{np.std(vl):.4f} | "
                f"max_step_loss={np.mean(ml):.4f} | "
                f"max|h|={np.mean(ph):.2f}+/-{np.std(ph):.2f} | "
                f"max||g||={np.mean(pg):.3f}"
            )


def make_recall_batch(rng: np.random.Generator, batch_size: int = 32, n_pairs: int = 4, n_keys: int = 8):
    # Keys: 0..n_keys-1, Values: n_keys..2*n_keys-1
    seqs = np.empty((batch_size, 4 * n_pairs), dtype=np.int64)
    for b in range(batch_size):
        keys = rng.choice(n_keys, size=n_pairs, replace=False)
        vals = rng.integers(n_keys, 2 * n_keys, size=n_pairs)
        perm = rng.permutation(n_pairs)
        for i in range(n_pairs):
            seqs[b, 2 * i] = keys[i]
            seqs[b, 2 * i + 1] = vals[i]
            seqs[b, 2 * n_pairs + 2 * i] = keys[perm[i]]
            seqs[b, 2 * n_pairs + 2 * i + 1] = vals[perm[i]]
    return seqs[:, :-1], seqs[:, 1:]


def experiment_4_associative_recall():
    print("\n=== Experiment 4: Out-of-Sample In-Context Associative Recall (5 seeds, d=32, L=2, 600 steps) ===")
    n_pairs, n_keys = 4, 8
    vocab_size = 2 * n_keys
    seq_len = 4 * n_pairs - 1  # 15
    query_target_positions = np.array([2 * n_pairs + 2 * i for i in range(n_pairs)])

    eval_rng = np.random.default_rng(777)
    eval_batches = [make_recall_batch(eval_rng, batch_size=64, n_pairs=n_pairs, n_keys=n_keys) for _ in range(10)]

    for act, m_val in [("swiglu", 3.0), ("powlu", 1.5), ("powlu", 3.0), ("powlu", 4.5)]:
        accs, q_losses, peak_hs = [], [], []
        for seed in (0, 1, 2, 3, 4):
            cfg = GPTConfig(
                vocab_size=vocab_size,
                d_model=32,
                n_heads=4,
                n_layers=2,
                max_seq_len=seq_len,
                activation=act,
                powlu_m=m_val,
            )
            model = GPT(cfg, seed=seed)
            opt = AdamW(model.params_and_grads(), lr=5e-3, weight_decay=0.01)
            brng = np.random.default_rng(100 + seed)
            peak_h = 0.0
            for _ in range(600):
                x, y = make_recall_batch(brng, batch_size=32, n_pairs=n_pairs, n_keys=n_keys)
                model.zero_grad()
                logits = model.forward(x)
                for blk in model.blocks:
                    h = blk.ffn._cache["gate"] * blk.ffn._cache["b"]
                    peak_h = max(peak_h, float(np.max(np.abs(h))))
                _, dl = cross_entropy_loss_and_grad(logits, y)
                model.backward(dl)
                opt.step()

            correct, total = 0, 0
            losses = []
            for x, y in eval_batches:
                logits = model.forward(x)
                q_logits = logits[:, query_target_positions, :]
                q_targets = y[:, query_target_positions]
                ql, _ = cross_entropy_loss_and_grad(q_logits, q_targets)
                losses.append(ql)
                preds = np.argmax(q_logits, axis=-1)
                correct += int(np.sum(preds == q_targets))
                total += q_targets.size
            accs.append(correct / total)
            q_losses.append(float(np.mean(losses)))
            peak_hs.append(peak_h)

        print(
            f"{act:6s} m={m_val:.1f} | "
            f"recall_acc={np.mean(accs)*100:.2f}%+/-{np.std(accs)*100:.2f}% | "
            f"query_loss={np.mean(q_losses):.4f}+/-{np.std(q_losses):.4f} | "
            f"max|h|={np.mean(peak_hs):.2f}"
        )


def main():
    text = inspect.getsource(difflib)
    tok = CharacterTokenizer(text)
    data = np.array(tok.encode(text), dtype=np.int64)
    split = int(0.8 * len(data))
    train_data, val_data = data[:split], data[split:]
    print(f"Corpus: difflib ({len(text)} chars, vocab_size={tok.vocab_size}, train={len(train_data)}, val={len(val_data)})")

    experiment_1_gate_envelope()
    experiment_2_multiseed_lm(train_data, val_data, tok.vocab_size)
    experiment_3_lr_and_clipping_stress(train_data, val_data, tok.vocab_size)
    experiment_4_associative_recall()


if __name__ == "__main__":
    main()
