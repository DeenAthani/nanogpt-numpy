import numpy as np

class AdamW:
    def __init__(
        self, 
        params_and_grads, 
        lr=3e-3, 
        betas=(0.9, 0.999), 
        eps=1e-8,
        weight_decay=0.01,
        max_grad_norm=1.0
        ):
        self.pgs = list(params_and_grads)
        self.lr = lr
        self.b1, self.b2 = betas
        self.eps = eps
        self.wd = weight_decay
        self.max_grad_norm = max_grad_norm
        self.t = 0
        self.m = [np.zeros_like(p) for p, _ in self.pgs]
        self.v = [np.zeros_like(p) for p, _ in self.pgs]

    def step(self):
        self.t += 1
        if self.max_grad_norm is not None:
            total_norm = np.sqrt(sum(np.sum(g * g) for _, g in self.pgs))
            clip_coef = min(1.0, self.max_grad_norm / (total_norm + 1e-6))
        else:
            clip_coef = 1.0
        
        for i, (p, g) in enumerate(self.pgs):
            g_clipped = g * clip_coef
            self.m[i] = self.b1 * self.m[i] + (1.0 - self.b1) * g_clipped
            self.v[i] = self.b2 * self.v[i] + (1.0 - self.b2) * (g_clipped ** 2)
            m_hat = self.m[i] / (1.0 - self.b1 ** self.t)
            v_hat = self.v[i] / (1.0 - self.b2 ** self.t)

            if p.ndim >= 2:
                p -= self.lr * self.wd * p
            p -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)
