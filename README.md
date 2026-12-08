# `nanogpt-numpy`: A Pure-NumPy GPT Engine and an Empirical Comparison of SwiGLU vs PowLU

**Author:** Salah al-Din T. (`DeenAthani`)  
**Date:** December 2026  

## Abstract

`nanogpt-numpy` is a from-scratch, pure-NumPy implementation of a decoder-only Transformer built without autograd frameworks. It pairs a modern pre-norm architecture—Root Mean Square Layer Normalisation (`RMSNorm`), Rotary Position Embeddings (`RoPE`), causal multi-head self-attention, weight-tied scaled token embeddings, and decoupled weight decay (`AdamW`)—with an explicit, hand-derived reverse-mode backpropagation engine in `float64`. Alongside the standard SwiGLU feed-forward sublayer, the repository implements the recently proposed Power Linear Unit (`PowLU`; Jiang et al., 2026) as a drop-in gated activation. Every analytical gradient in the model is verified against central finite differences, and SwiGLU is evaluated head-to-head against PowLU ($`m \in \{1.5, 3.0, 4.5\}`$) across scalar gate profiles, five-seed character-level language modelling, learning-rate and gradient-clipping stress tests, and out-of-sample in-context associative recall. At this `float64` micro-scale, there is little empirical evidence that PowLU improves clean validation cross-entropy at conservative learning rates; moreover, its elementwise fractional powers incur roughly a 40% CPU wall-clock penalty in un-fused NumPy. That being said, whilst validation loss parity at `lr = 3e-3` is unremarkable on its own, the behaviour of hidden-state ceilings, unclipped four-layer optimisation, and associative recall paints a rather different picture. Properly parameterised PowLU ($`m \in \{1.5, 3.0\}`$) reduces peak feed-forward activations by up to 58.9% at standard step sizes and 78.6% at aggressive learning rates, and remains essentially unaffected when gradient clipping is removed in four-layer runs where SwiGLU degrades. Conversely, raising $m$ to $4.5$ pushes moderate pre-activations above SwiGLU's linear gate, demonstrating that `powlu_m` cannot be treated as uniformly outlier-suppressing.

## 1. Introduction

Most minimal Transformer implementations offload differentiation to PyTorch's autograd engine, tucking the exact Jacobian structure of rotary rotations, masked softmax, weight-tied projections, and gated feed-forward branches behind a single `.backward()` call. `nanogpt-numpy` strips that abstraction back to first principles: every forward operator, intermediate cache, and vector-Jacobian product is written explicitly in `numpy` (`float64`) with no runtime dependencies save for NumPy itself (`numpy>=2.5.5`, Python `>=3.13`).

Beyond serving as a transparent, bottom-up Transformer reference, the repository examines a specific architectural claim. SwiGLU (Shazeer, 2020) has become the default gated feed-forward block in modern language models, yet Jiang et al. (2026) contend that because its gate approaches $a$ linearly for large positive $a$, multiplying it by an unactivated value branch induces roughly quadratic growth ($x^2\sigma(x)$ in the unary case), amplifying activation outliers and triggering training spikes. Their proposed alternative, PowLU, replaces that linear tail with an adaptive rational exponent $a^{m / (\sqrt{a} + 1)}$ on positive pre-activations so that positive growth remains asymptotically bounded.

Large-scale pre-training papers naturally focus on stability curves at 7.9B or 124B parameters under low-precision formats such as BF16 or FP8. A compact `float64` CPU implementation, by contrast, removes low-precision overflow and underflow by construction. That makes `nanogpt-numpy` a useful filter: any behavioural difference that still emerges between SwiGLU and PowLU here cannot be dismissed as low-precision rounding noise, and any claimed benefit that fails to materialise should be stated plainly rather than glossed over.

## 2. Architecture and Implementation Details

The codebase is built bottom-up: atomic differentiable layers are implemented first, verified individually against numerical finite differences, and only then wired into full Transformer blocks.

### 2.1 OOP Contract, Computational Graph, and Tensor Conventions

Every differentiable module inherits from the `Layer` abstract base class in [src/layers.py](src/layers.py), exposing a uniform three-method Abstract Data Type (ADT) interface whilst keeping weights, gradients, and cached intermediates encapsulated:

- `forward(*args, **kwargs)` evaluates the node in topological order along the computational graph (a Directed Acyclic Graph) and caches only the intermediates needed for derivatives.
- `backward(dout)` walks the graph in reverse order (LIFO), accumulating parameter gradients (`+=`) into internal buffers and returning the upstream gradient with respect to the input.
- `params_and_grads()` returns a list of `(param, grad)` array pairs for the optimiser and `GPT.zero_grad()`.

All computations run in `np.float64` so that central finite-difference checks achieve `< 1e-6` relative error without floating-point cancellation noise. Throughout the repository, tensor shapes follow the convention:

- $B$: batch size
- $T$: sequence length ($T \le$ `max_seq_len`)
- $`C = d_{\text{model}}`$: model embedding dimension
- $H$: number of attention heads (`n_heads`), with even head dimension $D = C / H$
- $V$: vocabulary size (`vocab_size`)

```text
Token IDs (B, T)
 │
 ▼
Embedding Lookup * sqrt(d_model) ◄──────────────┐  (Weight Tying: shared E)
 │                                              │
 ▼   ┌─── Repeat n_layers times ─────────────┐  │
 │   │  x = x + CausalAttention_RoPE(RMS(x)) │  │
 │   │  x = x + GatedFFN(RMS(x))             │  │
 │   └───────────────────────────────────────┘  │
 ▼                                              │
Final RMSNorm                                   │
 │                                              │
 ▼                                              │
Linear Projection (x @ W_embed.T) ──────────────┘
 │
 ▼
Logits (B, T, V) ──► Cross-Entropy Loss
```

### 2.2 Configuration, Tokenisation, and Atomic Layers

- **Configuration ([src/config.py](src/config.py)):** `GPTConfig` is a Python `dataclass` whose `__post_init__` enforces architectural invariants at construction time: positive dimensions, `d_model % n_heads == 0`, an even `head_dim` (required by RoPE's 2D coordinate pairing), and a valid `activation` (`"swiglu"` or `"powlu"`).
- **Character Tokeniser ([src/tokenizer.py](src/tokenizer.py)):** `CharacterTokenizer` maps sorted unique characters to integer IDs `0..V-1` and back via two Python dictionaries (`stoi` and `itos`), giving $O(1)$ average-case hash-table lookup for `encode()` and `decode()`.
- **Bias-Free Linear Layer ([src/layers.py](src/layers.py)):** Following modern Transformer conventions (such as T5 and GLU-variant architectures), `Linear` omits bias terms. Weights $`W \in \mathbb{R}^{d_{\text{in}} \times d_{\text{out}}}`$ are initialised from $`\mathcal{N}(0, 1/\sqrt{d_{\text{in}}})`$ to preserve activation variance across layers. Both `forward` and `backward` flatten leading dimensions `(..., d_in)` into 2D matrices `(N, d_in)` for BLAS matrix multiplication, computing $Y = XW$, $dW \leftarrow dW + X^\top dY$, and $dX = dY W^\top$.
- **Scaled Embedding & Weight Tying ([src/layers.py](src/layers.py), [src/model.py](src/model.py)):** `Embedding` acts as an $O(1)$ direct-access lookup table $E \in \mathbb{R}^{V \times C}$ initialised from $\mathcal{N}(0, 0.02^2)$ and scaled by $\sqrt{C}$:

```math
X_0 = \sqrt{C} \, E[\text{idx}]
```

A subtle NumPy pitfall arises in `Embedding.backward`: because the same token ID appears multiple times within a batch, buffered fancy indexing (`self.dW[idx] += dout * scale`) silently drops duplicate updates. The implementation therefore uses unbuffered scatter-addition via `np.add.at(self.dW, self._idx, dout * self.scale)`. At the output head in [src/model.py](src/model.py), the final normalised hidden state is projected back to vocabulary logits using the same matrix transposed without the input scale factor, $`Z = X_{\text{final}} E^\top \in \mathbb{R}^{B \times T \times V}`$. During `GPT.backward`, both the output-head gradient $`\partial \mathcal{L} / \partial E \leftarrow \partial \mathcal{L} / \partial E + \sum_{b,t} (\partial \mathcal{L} / \partial Z_{b,t})^\top X_{\text{final},b,t}`$ and the scatter-added lookup gradient accumulate into `self.embed.dW`.

### 2.3 Pre-Norm `RMSNorm`, RoPE, and Causal Self-Attention

Each residual sublayer in `TransformerBlock` ([src/model.py](src/model.py)) applies `RMSNorm` (Zhang & Sennrich, 2019) *prior* to transformation, leaving an unobstructed identity residual highway $x \leftarrow x + \text{Sublayer}(\text{RMSNorm}(x))$. Rather than computing both mean and variance, `RMSNorm` ([src/layers.py](src/layers.py)) rescales activations onto a unit sphere using only the root mean square statistic, with learnable gain $g \in \mathbb{R}^C$ initialised to ones and $\epsilon = 10^{-6}$:

```math
r(x) = \left(\frac{1}{C}\sum_{j=1}^{C} x_j^2 + \epsilon\right)^{-1/2}, \qquad \hat{x} = x \, r(x), \qquad y = g \odot \hat{x}
```

Rather than materialising a dense $C \times C$ Jacobian, `RMSNorm.backward` evaluates the vector-Jacobian product directly in $O(C)$ time:

```math
\begin{aligned} \frac{\partial \mathcal{L}}{\partial g} &\leftarrow \frac{\partial \mathcal{L}}{\partial g} + \sum_{\text{batch, seq}} \frac{\partial \mathcal{L}}{\partial y} \odot \hat{x}, \\ \frac{\partial \mathcal{L}}{\partial x} &= r(x)\left(\tilde{g} - \hat{x} \cdot \mathrm{mean}(\tilde{g} \odot \hat{x})\right), \qquad \tilde{g} = g \odot \frac{\partial \mathcal{L}}{\partial y} \end{aligned}
```

In [src/rope.py](src/rope.py), `RoPE` (Su et al., 2021) pre-computes interleaved cosine and sine tables up to `max_seq_len` using frequencies $`\theta_i = 10000^{-2i/D}`$ ($`i \in \{0, \dots, D/2 - 1\}`$), requires zero learnable parameters, and asserts $T \le$ `max_seq_len`. Pairs of coordinates $`(x_{2i}, x_{2i+1})`$ are rotated in 2D subspaces so that inner products $`q_m^\top k_n`$ depend naturally on relative displacement $m - n$. Because every 2D rotation matrix is orthogonal ($`R(\alpha_t)^\top = R(-\alpha_t)`$), `RoPE.backward` applies the exact inverse rotation simply by negating the sine term—requiring no per-step cache inside `RoPE`.

In [src/attention.py](src/attention.py), `CausalSelfAttention` projects $x$ through four bias-free `Linear` layers ($`W_q, W_k, W_v, W_o \in \mathbb{R}^{C \times C}`$), splits into shape `(B, H, T, D)`, rotates $Q$ and $K$ via `RoPE`, and computes scaled dot-product scores $(Q K^\top) / \sqrt{D}$. An upper-triangular boolean mask (`k=1`) sets strictly future positions ($j > i$) to $-\infty$ before a max-shifted softmax produces attention weights $P$ and outputs $O = PV$, which are merged back to `(B, T, C)` and projected through $W_o$. In the backward pass, the exact softmax Jacobian $`\text{d}S = P \odot (\text{d}P - \sum_j P_j \, \text{d}P_j) / \sqrt{D}`$ cleanly zeroes out masked entries where $`P_j = 0`$ without producing NaNs, and the gradients from the three input branches ($`W_q, W_k, W_v`$) are summed back into $x$.

### 2.4 Gated Feed-Forward Sublayer: SwiGLU vs PowLU

`GatedFFN` in [src/ffn.py](src/ffn.py) uses three bias-free linear projections ($`W_{\text{gate}}, W_{\text{val}}, W_{\text{out}}`$) with the standard parameter-neutral hidden dimension $`d_{\text{ff}} = \lfloor \frac{2}{3} \cdot 4C \rfloor = \lfloor \frac{8}{3} C \rfloor`$:

```math
a = x W_{\text{gate}}, \qquad b = x W_{\text{val}}, \qquad h = g(a) \odot b, \qquad y = h W_{\text{out}}
```

where the scalar gate $g(a)$ distinguishes the two activations:

```math
g_{\text{SwiGLU}}(a) = a\,\sigma(a), \qquad g_{\text{PowLU}}(a) = \begin{cases} a^{\frac{m}{\sqrt{a}+1}}\,\sigma(a), & a > 10^{-12} \\ a\,\sigma(a), & a \le 10^{-12} \end{cases}
```

A numerically stable `_sigmoid` helper avoids `exp()` overflow on large negative inputs by branching on the sign of $a$. For $a > 10^{-12}$, writing $p(a) = \frac{m}{\sqrt{a}+1}$ and applying logarithmic differentiation alongside the product rule yields the exact derivative implemented in `GatedFFN._act_backward`:

```math
g'_{\text{PowLU}}(a) = g_{\text{PowLU}}(a)\left[\frac{m}{a(\sqrt{a}+1)}\left(1 - \frac{\sqrt{a}\ln a}{2(\sqrt{a}+1)}\right) + (1 - \sigma(a))\right]
```

which reduces to the SiLU derivative $\sigma(a)(1 + a(1 - \sigma(a)))$ for $a \le 10^{-12}$. Both `_act_forward` and `_act_backward` substitute a safe dummy value (`a_safe = np.where(pos, a, 1.0)`) prior to evaluating `sqrt` and `log` so NumPy never emits invalid-value warnings on non-positive entries.

Two analytical properties of $`g_{\text{PowLU}}(a)`$ follow straight from inspecting $p(a)$, without needing to train a single step:

1. **Bounded asymptotic tail with a fixed stationary peak.** Since $\sigma(a) \to 1$ exponentially for large $a$, the gate tail is governed by $`\exp\left(\frac{m\ln a}{\sqrt{a}+1}\right)`$. Its exponent reaches a stationary maximum where $`\frac{d}{da}\left(\frac{\ln a}{\sqrt{a}+1}\right) = 0`$, i.e. $\ln a = 2(1 + a^{-1/2})$ at $a \approx 12.895$ regardless of $m$. Beyond $a \approx 12.895$, $`g'_{\text{PowLU}}(a)`$ turns slightly negative and $`g_{\text{PowLU}}(a) \to 1^+`$ as $a \to \infty$, capping the full FFN hidden state $g(a) \odot b$ at linear growth in the value projection $b$ rather than quadratic.
2. **A super-linear mid-range whenever $m > 2$.** Whenever $p(a) > 1$ for $a > 1$—specifically on $1 < a < (m - 1)^2$—we have $a^{p(a)} > a$, meaning PowLU actually *exceeds* SwiGLU over moderate positive pre-activations. For the default $m = 3.0$, this crossover sits at $`a^* = (3 - 1)^2 = 4`$; for $m = 4.5$, it extends all the way to $`a^* = 12.25`$; whilst for $m = 1.5$ ($`a^* = 0.25`$), the gate remains below SwiGLU for every $a > 1$.

### 2.5 Fused Cross-Entropy Loss, Optimisation, and Verification

Mean cross-entropy loss and its fused softmax gradient are computed together in `cross_entropy_loss_and_grad` ([src/model.py](src/model.py)) using the max-shifted log-sum-exp trick for numerical stability, collapsing the softmax–NLL Jacobian to $`\frac{\partial \mathcal{L}}{\partial \text{logits}} = \frac{1}{BT}(p - y_{\text{one-hot}})`$.

Parameter updates are handled by `AdamW` ([src/optim.py](src/optim.py); Loshchilov & Hutter, 2019), featuring optional global L2 gradient-norm clipping (`max_grad_norm = 1.0` by default, or `None` to disable) and decoupled weight decay applied strictly to two-dimensional weight matrices (`p.ndim >= 2`), leaving one-dimensional `RMSNorm` gain vectors unpenalised.

Correctness is enforced by 15 automated unit tests across [tests/test_gradients.py](tests/test_gradients.py), [tests/test_activations.py](tests/test_activations.py), and [tests/test_model.py](tests/test_model.py), covering:

- Central finite-difference checks (`eps = 1e-5`) across both parameter tensors and layer inputs for every atomic layer, loss function, and full multi-layer `GPT` model under both `swiglu` and `powlu` ($`m \in \{1.5, 3.0, 4.5\}`$).
- Duplicate token-ID scatter-add verification in `Embedding.backward`.
- Strict causal-mask leakage tests confirming that altering future tokens leaves all earlier logits unchanged to machine precision (`atol = 1e-12`).
- Exact single-step `AdamW` formula verification for both 1D and 2D parameters, sequence-length guards, and end-to-end training convergence.

## 3. Experimental Setup

All experiments were run in Python 3.13.5 with NumPy 2.5.5 in `float64` precision on CPU via [experiments/swiglu_vs_powlu.py](experiments/swiglu_vs_powlu.py). Every variant begins from identical parameter initialisation seeds (`seed`) and identical batch sampling sequences (`rng`).

1. **Scalar Gate Envelope (Experiment 1):** Evaluates `GatedFFN._act_forward` and `_act_backward` across $a \in [-5, 1000]$ and locates the empirical gate peak on a 200,000-point grid over $(0, 1000]$.
2. **Character-Level Language Modelling (Experiment 2):** Trains on Python's `difflib` standard-library source (`83,368` characters, `vocab_size = 94` via `CharacterTokenizer`), split contiguously into `66,694` training characters (80%) and `16,674` held-out validation characters (20%). Models use `d_model = 48`, `n_heads = 4`, `n_layers = 3`, `max_seq_len = 48` (`87,792` parameters), `batch_size = 16`, and `AdamW` (`lr = 3e-3`, `weight_decay = 0.01`, `max_grad_norm = 1.0`) for `600` steps across **5 random seeds** (`0..4`). Validation loss is averaged over 20 fixed batches (`15,360` tokens).
3. **Learning-Rate Sweep & Unclipped Stress Test (Experiment 3):**
   - *3A (3 seeds):* `d_model = 32`, `n_heads = 4`, `n_layers = 2`, `seq_len = 32`, `400` steps across `lr` $`\in \{0.003, 0.010, 0.020, 0.030\}`$ with `max_grad_norm = 1.0`.
   - *3B (3 seeds):* Deeper `n_layers = 4` (`d_model = 32`, `seq_len = 32`, `400` steps) at `lr = 0.020`, comparing default clipping (`max_grad_norm = 1.0`) against completely unclipped updates (`max_grad_norm = None`).
4. **Out-of-Sample In-Context Associative Recall (Experiment 4):** Fresh random sequences of length 16 consisting of 4 distinct key–value pairs (`8` keys, `8` values, `vocab_size = 16`) followed by the same 4 keys in permuted order. Models (`d_model = 32`, `n_heads = 4`, `n_layers = 2`, `seq_len = 15`) are trained for `600` steps (`batch_size = 32`, `lr = 5e-3`, **5 seeds**) and evaluated on 10 unseen batches (`640` episodes, `2,560` value queries; uniform chance = `12.50%`, $\ln 8 = 2.0794$).

## 4. Empirical Results: SwiGLU vs PowLU

### 4.1 Scalar Gate Profile and Peak Amplification

| Variant | Peak Gate (Grid) | Peak $a$ | $g(-1)$ | $g(1)$ | $g(2)$ | $g(4)$ | $g(20)$ | $g(100)$ | $g(1000)$ |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SwiGLU` | `1000.0000` (unbounded) | `1000.000` | `-0.2689` | `0.7311` | `1.7616` | `3.9281` | `20.0000` | `100.0000` | `1000.0000` |
| `PowLU (m=1.5)` | `2.3057` | `12.900` | `-0.2689` | `0.7311` | `1.3549` | `1.9640` | `2.2732` | `1.8738` | `1.3739` |
| `PowLU (m=3.0)` | `5.3163` | `12.895` | `-0.2689` | `0.7311` | `2.0842` | `3.9281` | `5.1673` | `3.5112` | `1.8875` |
| `PowLU (m=4.5)` | `12.2580` | `12.895` | `-0.2689` | `0.7311` | `3.2062` | `7.8561` | `11.7463` | `6.5793` | `2.5931` |

The measurements line up with both analytical predictions. At $a = 1000$, `SwiGLU` outputs `1000.0` with unit slope ($g'(1000) = 1.0000$), whereas `PowLU` settles back to `1.3739–2.5931` with a gentle negative derivative ($g'(20) = -0.0317$ and $g'(100) = -0.0105$ for $m = 3.0$). Yet at $a = 4$, `PowLU (m=4.5)` outputs `7.8561`—precisely double `SwiGLU`'s `3.9281`—and `PowLU (m=3.0)` still sits above `SwiGLU` at $a = 2$ (`2.0842` vs `1.7616`). Describing PowLU as strictly dampening without specifying $m$ and the active pre-activation range would therefore be imprecise.

### 4.2 Five-Seed Character-Level Language Modelling (`difflib`)

| Activation | Params | Train Loss | Val Loss | Val BPC | Peak $\max \lvert h \rvert$ | Peak $\lVert g \rVert_2$ | Latency (ms/step) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `SwiGLU` | `87,792` | `1.3914 ± 0.0133` | `1.8241 ± 0.0171` | `2.6316 ± 0.0246` | `39.29 ± 2.72` | `2.422 ± 0.196` | `8.41` |
| `PowLU (m=1.5)` | `87,792` | `1.3931 ± 0.0195` | `1.8221 ± 0.0145` | `2.6287 ± 0.0210` | `16.15 ± 0.97` | `2.386 ± 0.144` | `11.93` |
| `PowLU (m=3.0)` | `87,792` | `1.3906 ± 0.0174` | `1.8182 ± 0.0153` | `2.6231 ± 0.0221` | `29.63 ± 1.02` | `2.406 ± 0.205` | `11.78` |
| `PowLU (m=4.5)` | `87,792` | `1.4173 ± 0.0103` | `1.8071 ± 0.0180` | `2.6072 ± 0.0260` | `60.87 ± 2.92` | `2.433 ± 0.343` | `11.86` |

Strictly on clean held-out validation loss, there is no decisive winner here: `PowLU (m=4.5)` posts the lowest mean validation loss (`1.8071` vs `1.8241` for `SwiGLU`), yet that `0.0170` nat margin falls squarely within one standard deviation across seeds (`±0.0171–0.0180`) and comes alongside a slightly higher training loss (`1.4173` vs `1.3914`). What *does* separate cleanly across seeds is the peak FFN hidden magnitude $\max \lvert h \rvert$: `PowLU (m=1.5)` cuts it by **58.9%** (`16.15` vs `39.29`) and `PowLU (m=3.0)` by **24.6%** (`29.63` vs `39.29`), whilst `PowLU (m=4.5)` inflates it by **54.9%** (`60.87` vs `39.29`)—precisely because typical pre-activations sit inside the $1 < a < 12.25$ super-linear window. In addition, every PowLU configuration carries a **40%–42% CPU wall-clock penalty** (`11.78–11.93 ms` vs `8.41 ms`) in un-fused NumPy owing to its elementwise `sqrt`, fractional `power`, and `log` operations.

### 4.3 Learning-Rate Sensitivity and Unclipped Stress Tests

**Table 3A — Learning-Rate Sweep (`d_model=32, n_layers=2, T=32, 400 steps, 3 seeds, max_grad_norm=1.0`):**

| Learning Rate | `SwiGLU` Val / $\max \lvert h \rvert$ | `PowLU (m=1.5)` Val / $\max \lvert h \rvert$ | `PowLU (m=3.0)` Val / $\max \lvert h \rvert$ | `PowLU (m=4.5)` Val / $\max \lvert h \rvert$ |
| :---: | :---: | :---: | :---: | :---: |
| `0.003` | `2.0639 ± 0.0104` / `22.51` | `2.0550 ± 0.0194` / `11.13` | `2.0627 ± 0.0118` / `20.98` | `2.0616 ± 0.0111` / `42.34` |
| `0.010` | `2.0597 ± 0.0164` / `53.87` | `2.0494 ± 0.0183` / `19.04` | `2.0443 ± 0.0034` / `38.92` | `2.0425 ± 0.0215` / `82.48` |
| `0.020` | `2.1638 ± 0.0480` / `104.56` | `2.1166 ± 0.0137` / `28.03` | `2.1576 ± 0.0213` / `65.34` | `2.1412 ± 0.0466` / `175.30` |
| `0.030` | `2.2854 ± 0.0780` / `189.09` | `2.2939 ± 0.0422` / `40.53` | `2.2835 ± 0.0203` / `103.67` | `2.2698 ± 0.0251` / `293.52` |

**Table 3B — Four-Layer High-LR Stress Test (`d_model=32, n_layers=4, lr=0.020, 400 steps, 3 seeds`):**

| Clipping (`max_grad_norm`) | Activation | Val Loss | Max Step Loss | Peak $\max \lvert h \rvert$ | Peak $\lVert g \rVert_2$ |
| :---: | :--- | :---: | :---: | :---: | :---: |
| `1.0` | `SwiGLU` | `2.2190 ± 0.0099` | `4.5543` | `206.95 ± 46.87` | `2.427` |
| `1.0` | `PowLU (m=1.5)` | `2.2444 ± 0.0308` | `4.5552` | `38.91 ± 1.96` | `2.234` |
| `1.0` | `PowLU (m=3.0)` | `2.2274 ± 0.0489` | `4.5540` | `86.21 ± 11.77` | `2.033` |
| `None` (Unclipped) | `SwiGLU` | `2.2996 ± 0.0196` | `4.5543` | `273.96 ± 79.42` | `2.988` |
| `None` (Unclipped) | `PowLU (m=1.5)` | `2.2519 ± 0.0525` | `4.5552` | `41.21 ± 4.27` | `2.234` |
| `None` (Unclipped) | `PowLU (m=3.0)` | `2.2420 ± 0.0079` | `4.5540` | `85.33 ± 3.46` | `2.033` |

Under `float64` with pre-norm `RMSNorm`, neither activation suffers NaN divergence or mid-run loss spikes (`max_step_loss` simply records the initial random-weight step near $\ln 94 = 4.543$). Even so, stripping away gradient clipping reveals a clear split: `SwiGLU`'s validation loss degrades by `+0.0806` (`2.2190` → `2.2996`), its peak hidden activation climbs from `206.95` to `273.96 ± 79.42`, and its peak gradient norm rises to `2.988`. Both `PowLU (m=1.5)` and `PowLU (m=3.0)` remain nearly indifferent to whether clipping is active or disabled, with `PowLU (m=1.5)` reducing peak unclipped activations by **85.0%** (`41.21` vs `273.96`) and `PowLU (m=3.0)` cutting them by **68.9%** (`85.33` vs `273.96`).

### 4.4 Out-of-Sample In-Context Associative Recall

| Activation | Recall Accuracy (%) | Query Loss (nats) | Peak $\max \lvert h \rvert$ |
| :--- | :---: | :---: | :---: |
| `SwiGLU` | `42.65 ± 7.84` | `1.2197 ± 0.2337` | `169.72` |
| `PowLU (m=1.5)` | `46.26 ± 4.89` | `1.0810 ± 0.0709` | `37.81` |
| `PowLU (m=3.0)` | `47.95 ± 4.92` | `1.0674 ± 0.1133` | `77.80` |
| `PowLU (m=4.5)` | `42.99 ± 4.41` | `1.2118 ± 0.1261` | `155.95` |

All four variants clear the `12.50%` uniform baseline by a wide margin. `PowLU` at `m=1.5` and `m=3.0` achieves higher mean recall accuracy (`46.26%` and `47.95%` vs `42.65%`) alongside tighter cross-seed variance and markedly smaller hidden activations (`37.81` and `77.80` vs `169.72`). Given the `4.9%–7.8%` standard deviations at 600 steps, accuracy parity remains the conservative reading; what these figures do establish is that PowLU's bounded gate imposes no expressive penalty on in-context key–value lookup.

## 5. Discussion and Limitations

1. **Float64 masks low-precision failure modes:** Running in `float64` with pre-norm `RMSNorm` prevents the exponent overflow and underflow that motivate PowLU in BF16/FP16/FP8 pre-training. Accordingly, these stress tests capture activation inflation and sensitivity to missing gradient clipping rather than catastrophic divergence.
2. **Choosing $m$ matters more than the binary switch from SwiGLU:** Setting $m = 4.5$ reverses PowLU's outlier-suppression advantage across every character-modelling run tested (`max|h| = 293.52` at `lr=0.030` vs `189.09` for `SwiGLU`). Bear in mind that when pre-activations spend most of training inside $[1, 12]$, smaller values ($m \in [1.5, 3.0]$) are necessary to realise the intended ceiling.
3. **CPU compute overhead in pure NumPy:** Without fused GPU kernels, PowLU's `sqrt`, `power`, and `log` chain makes each step roughly 40% slower than SwiGLU (`11.78 ms` vs `8.41 ms` at `d_model=48, n_layers=3`).

## 6. Reproducibility, Usage, and Repository Layout

```text
nanogpt-numpy/
├── src/
│   ├── config.py        # GPTConfig dataclass and architectural invariants
│   ├── layers.py        # Layer ABC, bias-free Linear, scaled Embedding, RMSNorm
│   ├── rope.py          # Rotary Position Embeddings (precomputed cos/sin + inverse backward)
│   ├── attention.py     # Causal multi-head self-attention with RoPE
│   ├── ffn.py           # 3-matrix GatedFFN supporting SwiGLU and PowLU
│   ├── model.py         # TransformerBlock, weight-tied GPT, fused cross-entropy loss
│   ├── optim.py         # AdamW with decoupled weight decay and global L2 clipping
│   └── tokenizer.py     # Character-level hash-table tokeniser
├── tests/
│   ├── test_gradients.py    # Finite-difference checks across full GPT, layers, and loss
│   ├── test_activations.py  # SwiGLU vs PowLU gradients, continuity, and outlier checks
│   └── test_model.py        # Config validation, causal masking, AdamW formula & training
├── experiments/
│   └── swiglu_vs_powlu.py   # Reproducible 4-experiment benchmark suite
├── LICENSE              # MIT license
├── main.py              # Minimal uv package entrypoint
└── pyproject.toml       # Python >= 3.13, numpy >= 2.5.5
```

### Minimal Training Example

```python
import numpy as np
from src.config import GPTConfig
from src.model import GPT, cross_entropy_loss_and_grad
from src.optim import AdamW
from src.tokenizer import CharacterTokenizer

text = "To be, or not to be, that is the question. " * 4
tok = CharacterTokenizer(text)
ids = np.array(tok.encode(text), dtype=np.int64)
x, y = ids[:-1][None, :32], ids[1:][None, :32]

cfg = GPTConfig(
    vocab_size=tok.vocab_size,
    d_model=32,
    n_heads=4,
    n_layers=2,
    max_seq_len=32,
    activation="powlu",  # or "swiglu"
    powlu_m=3.0,
)
model = GPT(cfg, seed=42)
opt = AdamW(model.params_and_grads(), lr=1e-2, weight_decay=0.01)

for _ in range(80):
    model.zero_grad()
    logits = model.forward(x)
    loss, dlogits = cross_entropy_loss_and_grad(logits, y)
    model.backward(dlogits)
    opt.step()
```

### Running Tests and Benchmarks

```bash
# Install dependencies with uv
uv sync

# Run the full unit and gradient-check suite (15 tests)
uv run python -m unittest discover -s tests -v

# Reproduce the full SwiGLU vs PowLU empirical comparison
uv run python experiments/swiglu_vs_powlu.py
```

## References

- Jiang, P., Feng, Y., Peng, C., Zhao, Q., Liu, J., Chen, K., Zhang, Z., & Zhou, J. (2026). *PowLU: An Activation Function for Stable Pre-Training of LLMs*. arXiv:2605.25704.
- Loshchilov, I., & Hutter, F. (2019). *Decoupled Weight Decay Regularization*. International Conference on Learning Representations (ICLR).
- Shazeer, N. (2020). *GLU Variants Improve Transformer*. arXiv:2002.05202.
- Su, J., Lu, Y., Pan, S., Murtadha, A., Wen, B., & Liu, Y. (2021). *RoFormer: Enhanced Transformer with Rotary Position Embedding*. arXiv:2104.09864.
- Zhang, B., & Sennrich, R. (2019). *Root Mean Square Layer Normalization*. Advances in Neural Information Processing Systems (NeurIPS).
