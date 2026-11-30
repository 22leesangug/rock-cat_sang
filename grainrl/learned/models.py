"""Learned models.

Surrogate      design p                        -> normalised curve on a K-point grid
World model    (design after the edit, current curve, action) -> curve after the edit

Interface used everywhere else (numpy in, numpy out):
    surrogate.predict(P [n, D])                         -> [n, K]
    worldmodel.predict_next(P_next, C_prev, A [n])      -> [n, K]
Every prediction is clipped at 0 and divided by its maximum, like every simulated curve.

Implementations
    RFFRidgeSurrogate  numpy only (random Fourier features + ridge); used for tests and as a no-torch fallback
    TorchSurrogate     MLP, trained by scripts/train_surrogate.py
    TorchWorldModel    MLP predicting the change of the curve, trained by scripts/train_worldmodel.py

The torch classes import torch lazily and could not be run in the environment where they were written;
`check-grain.cmd --with-learned` exercises them on the user's machine.
"""
from __future__ import annotations

import copy
import json
import time
from pathlib import Path

import numpy as np

from .data import make_grid


def normalise_curves(c: np.ndarray) -> np.ndarray:
    c = np.clip(np.asarray(c, dtype=float), 0.0, None)
    m = c.max(axis=-1, keepdims=True)
    return c / np.maximum(m, 1e-9)


class _Base:
    kind = ""
    K = 0
    D = 0

    @property
    def grid(self) -> np.ndarray:
        return make_grid(self.K)

    def meta(self) -> dict:
        return {"kind": self.kind, "K": int(self.K), "D": int(self.D)}


# ------------------------------------------------------------------------------------ numpy surrogate
class RFFRidgeSurrogate(_Base):
    """Kernel ridge regression with random Fourier features (Gaussian kernel). No torch needed."""
    kind = "ridge_surrogate"

    def __init__(self, D: int, K: int, n_features: int = 2000, lengthscale: float = 0.5, ridge: float = 1e-4,
                 seed: int = 0):
        self.D, self.K, self.M, self.ls, self.ridge, self.seed = D, K, n_features, lengthscale, ridge, seed
        rng = np.random.default_rng(seed)
        self.W = rng.normal(0.0, 1.0 / lengthscale, (D, n_features))
        self.b = rng.uniform(0.0, 2 * np.pi, n_features)
        self.coef = None
        self.mean = None

    def _phi(self, P: np.ndarray) -> np.ndarray:
        return np.sqrt(2.0 / self.M) * np.cos(np.asarray(P, dtype=float) @ self.W + self.b)

    def fit(self, P: np.ndarray, C: np.ndarray) -> "RFFRidgeSurrogate":
        Phi = self._phi(P)
        self.mean = C.mean(axis=0)
        A = Phi.T @ Phi + self.ridge * len(P) * np.eye(self.M)
        self.coef = np.linalg.solve(A, Phi.T @ (C - self.mean))
        return self

    def predict(self, P) -> np.ndarray:
        P = np.atleast_2d(np.asarray(P, dtype=float))
        return normalise_curves(self._phi(P) @ self.coef + self.mean)

    def meta(self) -> dict:
        return {**super().meta(), "n_features": self.M, "lengthscale": self.ls, "ridge": self.ridge, "seed": self.seed}

    def save_weights(self, d: Path) -> None:
        np.savez_compressed(d / "weights.npz", coef=self.coef, mean=self.mean)

    @classmethod
    def load(cls, d: Path, meta: dict) -> "RFFRidgeSurrogate":
        m = cls(meta["D"], meta["K"], meta["n_features"], meta["lengthscale"], meta["ridge"], meta["seed"])
        z = np.load(d / "weights.npz")
        m.coef, m.mean = z["coef"], z["mean"]
        return m


# ------------------------------------------------------------------------------------ torch models
def _mlp(nn, d_in: int, hidden, d_out: int):
    layers, d = [], d_in
    for h in hidden:
        layers += [nn.Linear(d, h), nn.SiLU()]
        d = h
    layers.append(nn.Linear(d, d_out))
    return nn.Sequential(*layers)


def _train_loop(net, X, Y, Xv, Yv, epochs, batch, lr, patience, device, log, loss_fn):
    """Shared AdamW + cosine schedule + early stopping on validation loss. Returns the best epoch's loss."""
    import torch
    net.to(device)
    X, Y = torch.tensor(X, dtype=torch.float32, device=device), torch.tensor(Y, dtype=torch.float32, device=device)
    Xv, Yv = torch.tensor(Xv, dtype=torch.float32, device=device), torch.tensor(Yv, dtype=torch.float32, device=device)
    opt = torch.optim.AdamW(net.parameters(), lr=lr, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))
    best, best_state, bad = float("inf"), None, 0
    t0 = time.time()
    for ep in range(1, epochs + 1):
        net.train()
        perm = torch.randperm(len(X), device=device)
        for i in range(0, len(X), batch):
            idx = perm[i:i + batch]
            opt.zero_grad()
            loss = loss_fn(net(X[idx]), Y[idx])
            loss.backward()
            opt.step()
        sched.step()
        net.eval()
        with torch.no_grad():
            val = float(loss_fn(net(Xv), Yv))
        if val < best - 1e-9:
            best, bad = val, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            bad += 1
        if ep == 1 or ep % 10 == 0:
            log(f"  epoch {ep:4d}  val loss {val:.6f}  best {best:.6f}  ({time.time() - t0:.0f}s)")
        if bad >= patience:
            log(f"  early stop at epoch {ep} (no improvement for {patience})")
            break
    net.load_state_dict(best_state)
    net.cpu().eval()
    return best


def _loss():
    import torch
    mse, l1 = torch.nn.MSELoss(), torch.nn.L1Loss()
    return lambda a, b: mse(a, b) + 0.5 * l1(a, b)        # the L1 term keeps the sharp corners of stepped curves


class TorchSurrogate(_Base):
    kind = "torch_surrogate"

    def __init__(self, D: int, K: int, hidden=(256, 256, 256), seed: int = 0):
        self.D, self.K, self.hidden, self.seed = D, K, tuple(hidden), seed
        self.net = None

    def fit(self, P, C, Pv, Cv, epochs: int = 300, batch: int = 256, lr: float = 1e-3, patience: int = 30,
            device: str = "cpu", log=print) -> float:
        import torch
        torch.manual_seed(self.seed)
        self.net = _mlp(torch.nn, self.D, self.hidden, self.K)
        return _train_loop(self.net, P, C, Pv, Cv, epochs, batch, lr, patience, device, log, _loss())

    def predict(self, P) -> np.ndarray:
        import torch
        P = np.atleast_2d(np.asarray(P, dtype=np.float32))
        with torch.no_grad():
            out = self.net(torch.tensor(P)).numpy()
        return normalise_curves(out)

    def meta(self) -> dict:
        return {**super().meta(), "hidden": list(self.hidden), "seed": self.seed}

    def save_weights(self, d: Path) -> None:
        import torch
        torch.save(self.net.state_dict(), d / "weights.pt")

    @classmethod
    def load(cls, d: Path, meta: dict) -> "TorchSurrogate":
        import torch
        m = cls(meta["D"], meta["K"], meta["hidden"], meta.get("seed", 0))
        m.net = _mlp(torch.nn, m.D, m.hidden, m.K)
        m.net.load_state_dict(torch.load(d / "weights.pt", map_location="cpu", weights_only=True))
        m.net.eval()
        return m


class TorchWorldModel(_Base):
    """Predicts the CHANGE of the normalised curve caused by one edit (so a no-op edit is easy to get right)."""
    kind = "torch_worldmodel"

    def __init__(self, D: int, K: int, n_actions: int, hidden=(512, 512, 512), seed: int = 0):
        self.D, self.K, self.n_actions, self.hidden, self.seed = D, K, n_actions, tuple(hidden), seed
        self.net = None

    def _inputs(self, P_next, C_prev, A) -> np.ndarray:
        onehot = np.zeros((len(A), self.n_actions), dtype=np.float32)
        onehot[np.arange(len(A)), np.asarray(A, dtype=int)] = 1.0
        return np.concatenate([np.asarray(P_next, dtype=np.float32), np.asarray(C_prev, dtype=np.float32), onehot], axis=1)

    def fit(self, P_next, C_prev, C_next, A, val, epochs: int = 300, batch: int = 256, lr: float = 1e-3,
            patience: int = 30, noise: float = 0.01, device: str = "cpu", log=print, seed: int | None = None) -> float:
        """val = (P_next, C_prev, C_next, A) of held-out transitions.

        Noise on the input curve teaches the model to pull a slightly wrong curve back towards the truth,
        which limits error build-up over many edits (the target is measured from the noisy curve)."""
        import torch
        torch.manual_seed(self.seed if seed is None else seed)
        self.net = _mlp(torch.nn, self.D + self.K + self.n_actions, self.hidden, self.K)
        rng = np.random.default_rng(self.seed)
        # fixed noisy copy for the training inputs, redrawn once; validation stays noise free
        Cn = np.clip(C_prev + rng.normal(0.0, noise, C_prev.shape), 0.0, None)
        X, Y = self._inputs(P_next, Cn, A), (C_next - Cn).astype(np.float32)
        Xv, Yv = self._inputs(*[val[0], val[1], val[3]]), (val[2] - val[1]).astype(np.float32)
        return _train_loop(self.net, X, Y, Xv, Yv, epochs, batch, lr, patience, device, log, _loss())

    def predict_next(self, P_next, C_prev, A) -> np.ndarray:
        import torch
        P_next, C_prev, A = np.atleast_2d(P_next), np.atleast_2d(C_prev), np.atleast_1d(A)
        with torch.no_grad():
            delta = self.net(torch.tensor(self._inputs(P_next, C_prev, A))).numpy()
        return normalise_curves(np.asarray(C_prev, dtype=float) + delta)

    def meta(self) -> dict:
        return {**super().meta(), "n_actions": self.n_actions, "hidden": list(self.hidden), "seed": self.seed}

    def save_weights(self, d: Path) -> None:
        import torch
        torch.save(self.net.state_dict(), d / "weights.pt")

    @classmethod
    def load(cls, d: Path, meta: dict) -> "TorchWorldModel":
        import torch
        m = cls(meta["D"], meta["K"], meta["n_actions"], meta["hidden"], meta.get("seed", 0))
        m.net = _mlp(torch.nn, m.D + m.K + m.n_actions, m.hidden, m.K)
        m.net.load_state_dict(torch.load(d / "weights.pt", map_location="cpu", weights_only=True))
        m.net.eval()
        return m


# ------------------------------------------------------------------------------------ persistence
KINDS = {c.kind: c for c in (RFFRidgeSurrogate, TorchSurrogate, TorchWorldModel)}


def save_model(model, directory, extra: dict | None = None) -> Path:
    """directory/meta.json + weights. `extra` carries provenance (family, design-space size, data hash, metrics ...)."""
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    model.save_weights(d)
    (d / "meta.json").write_text(json.dumps({**model.meta(), **(extra or {})}, indent=2), encoding="utf-8")
    return d


def load_model(directory):
    d = Path(directory)
    meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
    if meta["kind"] not in KINDS:
        raise ValueError(f"unknown model kind {meta['kind']!r} in {d}")
    model = KINDS[meta["kind"]].load(d, meta)
    model.provenance = meta
    return model


def is_worldmodel(model) -> bool:
    return hasattr(model, "predict_next")
