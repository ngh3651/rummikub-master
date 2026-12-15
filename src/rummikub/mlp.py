"""A tiny NumPy MLP with Adam: enough for CPU self-play, no deep-learning dependency.

Architecture: DIM -> h1 -> h2 -> outputs, ReLU. Output 0 is the value: its sigmoid is the
win probability, trained with binary cross-entropy against the TD target (1 = win,
0 = loss, 1/k on a k-way tie). Weights are plain arrays so worker processes can receive
them cheaply.

Extra outputs (PLAN_V2 stage 3, "auxiliary targets") share the hidden layers and only
shape what those layers learn: every agent reads output 0 alone. Their kinds are listed
in ``heads`` (one per extra output): ``"bce"`` (a probability, sigmoid + cross-entropy),
``"mse"`` (a number, linear + squared error) and ``"soft"`` (a group of outputs that
together form one softmax, e.g. who wins among the seats). ``value_only()`` drops them
for deployment, so the browser, the phone and the Rust code see the usual one-output net.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np


class MLP:
    def __init__(self, dim: int, hidden=(256, 128), seed: int = 0, lr: float = 1e-3,
                 heads: tuple = ()):
        rng = np.random.default_rng(seed)
        sizes = [dim, *hidden, 1 + len(heads)]
        self.params: list[np.ndarray] = []
        for a, b in zip(sizes[:-1], sizes[1:]):
            self.params.append((rng.standard_normal((a, b)) * np.sqrt(2.0 / a)).astype(np.float32))
            self.params.append(np.zeros(b, dtype=np.float32))
        self.heads = tuple(heads)
        self.lr = lr
        self.m = [np.zeros_like(p) for p in self.params]
        self.v = [np.zeros_like(p) for p in self.params]
        self.t = 0
        self.last_aux_loss = 0.0

    @property
    def n_out(self) -> int:
        return self.params[-1].shape[0]

    # ------------------------------------------------------------------ inference
    def outputs(self, x: np.ndarray) -> np.ndarray:
        """Raw outputs (before sigmoid/softmax), one column per output."""
        h = x
        n_layers = len(self.params) // 2
        for i in range(n_layers):
            W, b = self.params[2 * i], self.params[2 * i + 1]
            h = h @ W + b
            if i < n_layers - 1:
                np.maximum(h, 0.0, out=h)
        return h

    def logits(self, x: np.ndarray) -> np.ndarray:
        return self.outputs(x)[:, 0]

    def predict(self, x: np.ndarray) -> np.ndarray:
        z = self.logits(np.atleast_2d(x).astype(np.float32, copy=False))
        return 1.0 / (1.0 + np.exp(-np.clip(z, -30, 30)))

    def predict_heads(self, x: np.ndarray) -> np.ndarray:
        """The extra outputs as the numbers they predict (probabilities for "bce" and
        "soft" heads, the plain value for "mse" heads)."""
        z = self.outputs(np.atleast_2d(x).astype(np.float32, copy=False))[:, 1:]
        out = np.empty_like(z)
        kinds = np.array(self.heads)
        b = kinds == "bce"
        out[:, b] = 1.0 / (1.0 + np.exp(-np.clip(z[:, b], -30, 30)))
        m = kinds == "mse"
        out[:, m] = z[:, m]
        s = kinds == "soft"
        if s.any():
            e = np.exp(z[:, s] - z[:, s].max(axis=1, keepdims=True))
            out[:, s] = e / e.sum(axis=1, keepdims=True)
        return out

    # ------------------------------------------------------------------ training
    def gradients(self, x: np.ndarray, y: np.ndarray, aux_y: Optional[np.ndarray] = None,
                  aux_w: Optional[np.ndarray] = None) -> tuple[float, list[np.ndarray]]:
        """Mean binary cross-entropy of the value output and its gradient for every
        parameter. ``aux_y``/``aux_w`` (rows x extra outputs): targets and per-entry
        weights of the extra outputs (weight 0 = no target; in a "soft" group the weight
        also marks which members exist, e.g. the seats of a 3-player game). Their weighted
        losses are added to the gradient; ``last_aux_loss`` keeps their sum."""
        x = x.astype(np.float32, copy=False)
        y = y.astype(np.float32, copy=False)
        n = len(y)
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
        grad = np.zeros_like(acts[-1])                       # dL/d(outputs)
        grad[:, 0] = (p - y) / n
        self.last_aux_loss = 0.0
        if aux_y is not None and self.heads:
            self.last_aux_loss = self._aux_grad(acts[-1][:, 1:], aux_y, aux_w, grad[:, 1:], n)
        grad = grad.astype(acts[-1].dtype, copy=False)
        grads: list[np.ndarray] = [None] * len(self.params)  # type: ignore
        for i in range(n_layers - 1, -1, -1):
            a_prev = acts[i]
            W = self.params[2 * i]
            grads[2 * i] = a_prev.T @ grad
            grads[2 * i + 1] = grad.sum(axis=0)
            if i > 0:
                grad = (grad @ W.T) * (acts[i] > 0)
        return loss, grads

    def _aux_grad(self, z: np.ndarray, t: np.ndarray, w: np.ndarray, out: np.ndarray, n: int) -> float:
        """Writes d(weighted aux loss)/dz into ``out``; returns that loss."""
        t = t.astype(np.float32, copy=False)
        w = w.astype(np.float32, copy=False)
        kinds = np.array(self.heads)
        total = 0.0
        b = kinds == "bce"
        if b.any():
            q = 1.0 / (1.0 + np.exp(-np.clip(z[:, b], -30, 30)))
            total += float(-(w[:, b] * (t[:, b] * np.log(q + 1e-6) + (1 - t[:, b]) * np.log(1 - q + 1e-6))).sum() / n)
            out[:, b] = w[:, b] * (q - t[:, b]) / n
        m = kinds == "mse"
        if m.any():
            d = z[:, m] - t[:, m]
            total += float((w[:, m] * d * d).sum() / (2 * n))
            out[:, m] = w[:, m] * d / n
        s = kinds == "soft"
        if s.any():
            ws = w[:, s]
            live = ws > 0
            zs = np.where(live, z[:, s], -np.inf)
            row = ws.max(axis=1)                                   # the group's weight in this row
            ok = row > 0
            zmax = np.where(ok, zs.max(axis=1), 0.0)
            e = np.where(live, np.exp(zs - zmax[:, None]), 0.0)
            q = e / np.maximum(e.sum(axis=1, keepdims=True), 1e-30)
            ts = t[:, s]
            total += float(-(row[:, None] * ts * np.log(q + 1e-6) * live).sum() / n)
            out[:, s] = np.where(live, row[:, None] * (q - ts) / n, 0.0)
        return total

    def train_step(self, x: np.ndarray, y: np.ndarray, aux_y: Optional[np.ndarray] = None,
                   aux_w: Optional[np.ndarray] = None) -> float:
        loss, grads = self.gradients(x, y, aux_y, aux_w)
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
        extra = self.params[-1].shape[0] - 1
        if len(self.heads) != extra:
            self.heads = tuple(self.heads[:extra]) + ("bce",) * max(0, extra - len(self.heads))
        if [m.shape for m in self.m] != [p.shape for p in self.params]:
            self.m = [np.zeros_like(p) for p in self.params]
            self.v = [np.zeros_like(p) for p in self.params]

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

    def add_heads(self, heads: tuple, seed: int = 0) -> None:
        """Append extra outputs of the given kinds. Output 0 and everything below it keep
        their weights, so the value is unchanged until training moves the shared layers."""
        if not heads:
            return
        rng = np.random.default_rng(seed)
        W, b = self.params[-2], self.params[-1]
        new_w = (rng.standard_normal((W.shape[0], len(heads))) * np.sqrt(2.0 / W.shape[0]) * 0.1).astype(np.float32)
        self.params[-2] = np.concatenate([W, new_w], axis=1)
        self.params[-1] = np.concatenate([b, np.zeros(len(heads), dtype=np.float32)])
        for st in (self.m, self.v):
            st[-2] = np.concatenate([st[-2], np.zeros((W.shape[0], len(heads)), dtype=st[-2].dtype)], axis=1)
            st[-1] = np.concatenate([st[-1], np.zeros(len(heads), dtype=st[-1].dtype)])
        self.heads = tuple(self.heads) + tuple(heads)

    def value_only(self) -> "MLP":
        """The same network with output 0 only (what agents use and what gets deployed)."""
        ws = self.get_weights()
        ws[-2] = ws[-2][:, :1]
        ws[-1] = ws[-1][:1]
        net = MLP(ws[0].shape[0], hidden=tuple(w.shape[1] for w in ws[0:-2:2]), lr=self.lr)
        net.set_weights(ws)
        return net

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
