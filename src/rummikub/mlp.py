"""A tiny NumPy MLP with Adam: enough for CPU self-play, no deep-learning dependency.

Architecture: DIM -> h1 -> h2 -> 1, ReLU, sigmoid output = win probability.
Loss: binary cross-entropy against the game outcome (1 = win, 0 = loss, 1/k on a
k-way tie). Weights are plain arrays so worker processes can receive them cheaply.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np


class MLP:
    def __init__(self, dim: int, hidden=(256, 128), seed: int = 0, lr: float = 1e-3):
        rng = np.random.default_rng(seed)
        sizes = [dim, *hidden, 1]
        self.params: list[np.ndarray] = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.params.append((rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32))
            self.params.append(np.zeros(b, dtype=np.float32))
        self.lr = lr
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0

    # ------------------------------------------------------------------ inference
    def logits(self, x: np.ndarray) -> np.ndarray:
        h = x
        n_layers = len(self.params) // 2
        for i in range(n_layers):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            h = h @ W + b
            if i < n_layers - 1:
                np.maximum(h, 0.0, out=h)
        return h[:, 0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(np.atleast_2d(x).astype(np.float32, copy=False))
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    # ------------------------------------------------------------------ training
    def gradients(self, x: np.ndarray, y: np.ndarray) -> tuple[float, list[np.ndarray]]:
        """Mean binary cross-entropy and its gradient for every parameter."""
        x = x.astype(np.float32, copy=False)
        y = y.astype(np.float32, copy=False)
        n_layers = len(self.params) // 2
        acts = [x]
        h = x
        for i in range(n_layers):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            h = h @ W + b
            if i < n_layers - 1:
                h = np.maximum(h, 0.0)
            acts.append(h)
        z = acts[-1][:, 0]
        p = 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))
        eps = 1e-6
        loss = float(-np.mean(y * np.log(p + eps) + (1 - y) * np.log(1 - p + eps)))
        grad = ((p - y) / len(y))[:, None].astype(np.float32)  # dL/dz
        grads: list[np.ndarray] = [None] * len(self.params)  # type: ignore
        for i in range(n_layers - 1, -1, -1):
            a_prev = acts[i]
            W = self.params[2 * i]
            grads[2 * i] = a_prev.T @ grad
            grads[2 * i + 1] = grad.sum(axis=0)
            if i > 0:
                grad = (grad @ W.T) * (acts[i] > 0)
        return loss, grads

    def train_step(self, x: np.ndarray, y: np.ndarray) -> float:
        loss, grads = self.gradients(x, y)
        self.t += 1
        b1, b2, e = 0.9, 0.999, 1e-8
        for k, g in enumerate(grads):
            self.m[k] = b1 * self.m[k] + (1 - b1) * g
            self.v[k] = b2 * self.v[k] + (1 - b2) * g * g
            mh = self.m[k] / (1 - b1 ** self.t)
            vh = self.v[k] / (1 - b2 ** self.t)
            self.params[k] -= (self.lr * mh / (np.sqrt(vh) + e)).astype(np.float32)
        return loss

    # ------------------------------------------------------------------ io
    def get_weights(self) -> list[np.ndarray]:
        return [p.copy() for p in self.params]

    def set_weights(self, ws: list[np.ndarray]) -> None:
        self.params = [w.astype(np.float32).copy() for w in ws]

    def widen_input(self, new_dim: int) -> None:
        """Append zero-weight inputs (new features start with no effect on the output)."""
        old = self.params[0].shape[0]
        if new_dim < old:
            raise ValueError("can only add inputs")
        extra = new_dim - old
        pad = lambda a: np.concatenate([a, np.zeros((extra, a.shape[1]), dtype=a.dtype)])
        self.params[0] = pad(self.params[0])
        self.m[0] = pad(self.m[0])
        self.v[0] = pad(self.v[0])

    def save(self, path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        np.savez(path, *self.params)

    @classmethod
    def load(cls, path) -> "MLP":
        data = np.load(path)
        ws = [data[f"arr_{i}"] for i in range(len(data.files))]
        net = cls(ws[0].shape[0], hidden=tuple(w.shape[1] for w in ws[0:-2:2]))
        net.set_weights(ws)
        return net
