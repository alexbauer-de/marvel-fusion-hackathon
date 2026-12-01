"""The surrogate of E-surrogate-search: an ensemble of small neural networks that predicts a design's log ρR on the
search cells from its family's unit parameters, and proposals that maximise its mean plus κ times its spread.

Written in NumPy alone, so that it runs on any node's CPUs: five MLPs of two hidden layers of 256 SiLU units each,
trained together by Adam on minibatches, each from its own start and on its own bootstrap of the data. Everything is
float64.
"""

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from laser_fusion.design import violations
from laser_fusion.search import FAMILIES, Family


@dataclass
class Data:
    """One family's and case's simulated designs: unit vectors, ρR, the search each came from, and its step."""

    x: np.ndarray
    rhor: np.ndarray
    search: np.ndarray
    step: np.ndarray


def load(path: Path, family: str, case: str) -> Data:
    """Read the designs `extract.py` gathered for one family and case, in the family's unit cube."""
    rows = [row for row in json.loads(Path(path).read_text(encoding="utf-8"))
            if row["family"] == family and row["case"] == case]
    known = FAMILIES[family]
    names = [parameter.name for parameter in known.parameters]
    x = np.array([known.unit_of(dict(zip(names, row["parameters"]))) for row in rows], dtype=np.float64)
    return Data(x.reshape(-1, len(names)), np.array([float(row["rhor"]) for row in rows], dtype=np.float64),
                np.array([row["search"] or row["run"] for row in rows]),
                np.array([row["step"] or 0 for row in rows], dtype=np.int64))


def silu(z: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """SiLU and its derivative."""
    s = 1.0 / (1.0 + np.exp(-z))
    return z * s, s * (1.0 + z * (1.0 - s))


class Ensemble:
    """Five MLPs trained together; `predict` gives their mean and spread in log ρR."""

    def __init__(self, dimension: int, members: int = 5, hidden: int = 256, seed: int = 0):
        self.generator = np.random.default_rng(seed)
        g = self.generator
        self.p = {"w1": g.normal(0, np.sqrt(2 / dimension), (members, dimension, hidden)),
                  "b1": np.zeros((members, 1, hidden)),
                  "w2": g.normal(0, np.sqrt(2 / hidden), (members, hidden, hidden)),
                  "b2": np.zeros((members, 1, hidden)),
                  "w3": g.normal(0, np.sqrt(1 / hidden), (members, hidden, 1)),
                  "b3": np.zeros((members, 1, 1))}
        self.m = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.v = {k: np.zeros_like(v) for k, v in self.p.items()}
        self.t = 0
        self.members = members
        self.y_mean, self.y_std = 0.0, 1.0

    def _forward(self, x: np.ndarray):
        """x: (members, n, d) → outputs (members, n) and what the backward pass needs."""
        p = self.p
        z1 = x @ p["w1"] + p["b1"]
        a1, d1 = silu(z1)
        z2 = a1 @ p["w2"] + p["b2"]
        a2, d2 = silu(z2)
        out = (a2 @ p["w3"] + p["b3"])[..., 0]
        return out, (x, a1, d1, a2, d2)

    def _backward(self, dout: np.ndarray, cache) -> tuple[dict, np.ndarray]:
        """Gradients of the parameters and of the inputs for an output gradient (members, n)."""
        x, a1, d1, a2, d2 = cache
        p = self.p
        g = {"w3": np.swapaxes(a2, 1, 2) @ dout[..., None], "b3": dout.sum(1)[:, None, None]}
        dz2 = (dout[..., None] @ np.swapaxes(p["w3"], 1, 2)) * d2
        g["w2"] = np.swapaxes(a1, 1, 2) @ dz2
        g["b2"] = dz2.sum(1, keepdims=True)
        dz1 = (dz2 @ np.swapaxes(p["w2"], 1, 2)) * d1
        g["w1"] = np.swapaxes(x, 1, 2) @ dz1
        g["b1"] = dz1.sum(1, keepdims=True)
        return g, dz1 @ np.swapaxes(p["w1"], 1, 2)

    def fit(self, x: np.ndarray, log_rhor: np.ndarray, steps: int, batch: int = 256, rate: float = 1e-3,
            decay: float = 1e-4, rescale: bool = True) -> float:
        """Train every member on its own bootstrap minibatches; returns the last mean squared error, scaled."""
        if rescale:
            self.y_mean, self.y_std = float(log_rhor.mean()), float(log_rhor.std() + 1e-9)
        y = (log_rhor - self.y_mean) / self.y_std
        n = len(y)
        loss = 0.0
        for _ in range(steps):
            index = self.generator.integers(0, n, (self.members, min(batch, n)))
            out, cache = self._forward(x[index])
            error = out - y[index]
            loss = float((error ** 2).mean())
            grads, _ = self._backward(2 * error / error.shape[1], cache)
            self.t += 1
            for k in self.p:
                grad = grads[k] + decay * self.p[k]
                self.m[k] = 0.9 * self.m[k] + 0.1 * grad
                self.v[k] = 0.999 * self.v[k] + 0.001 * grad ** 2
                self.p[k] -= rate * (self.m[k] / (1 - 0.9 ** self.t)) / (np.sqrt(self.v[k] / (1 - 0.999 ** self.t)) + 1e-8)
        return loss

    def outputs(self, x: np.ndarray) -> np.ndarray:
        """Every member's prediction of log ρR, (members, n)."""
        out = np.concatenate([self._forward(np.broadcast_to(chunk, (self.members, *chunk.shape)))[0]
                              for chunk in np.array_split(x, max(1, len(x) // 2048))], axis=1)
        return out * self.y_std + self.y_mean

    def predict(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The mean and the spread of the members' log ρR."""
        out = self.outputs(x)
        return out.mean(0), out.std(0)

    def ucb_gradient(self, x: np.ndarray, kappa: float) -> tuple[np.ndarray, np.ndarray]:
        """The UCB, mean + κ·spread of log ρR, and its gradient with respect to the inputs."""
        out, cache = self._forward(np.broadcast_to(x, (self.members, *x.shape)))
        mean, spread = out.mean(0), out.std(0) + 1e-9
        dout = (1.0 / self.members + kappa * (out - mean) / (self.members * spread)) * self.y_std
        _, dx = self._backward(dout, cache)
        return (mean + kappa * spread) * self.y_std + self.y_mean, dx.sum(0)


def spearman(a: np.ndarray, b: np.ndarray) -> float:
    """Spearman's rank correlation, ties broken by order."""
    if len(a) < 3:
        return float("nan")
    ra, rb = np.argsort(np.argsort(a)), np.argsort(np.argsort(b))
    return float(np.corrcoef(ra, rb)[0, 1])


def propose(ensemble: Ensemble, family: Family, case: str, known: np.ndarray, best: np.ndarray, count: int,
            kappa: float = 1.0, starts: int = 256, steps: int = 150, rate: float = 0.01, distance: float = 0.02,
            radius: float = 0.1, seed: int = 0) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Choose a batch of designs by maximising the UCB from many starts within the unit cube.

    Every start lies near one of the best designs simulated so far, and Adam climbs the UCB from it within a trust box
    of half-width `radius` around that design, where the ensemble has seen data. The batch takes the highest that the
    brief's check accepts and that lie at least `distance` (RMS over coordinates) from each other and from every
    design simulated.
    Args:
        ensemble: The trained ensemble.
        family: The family whose unit cube is searched.
        case: The case, for the brief's check.
        known: Every unit vector simulated so far, (n, d).
        best: The best simulated unit vectors, to start near, (k, d).
        count: How many to propose.
    Returns:
        The proposals' unit vectors, their predicted mean log ρR, and their spread.
    """
    g = np.random.default_rng(seed)
    d = known.shape[1]
    anchors = best[g.integers(0, len(best), starts)]
    low, high = np.clip(anchors - radius, 0, 1), np.clip(anchors + radius, 0, 1)
    x = np.clip(anchors + g.normal(0, radius / 3, anchors.shape), low, high)
    m, v = np.zeros_like(x), np.zeros_like(x)
    for t in range(1, steps + 1):
        _, grad = ensemble.ucb_gradient(x, kappa)
        m = 0.9 * m + 0.1 * grad
        v = 0.999 * v + 0.001 * grad ** 2
        x = np.clip(x + rate * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8), low, high)
    ucb, _ = ensemble.ucb_gradient(x, kappa)
    chosen: list[np.ndarray] = []
    for index in np.argsort(-ucb):
        candidate = x[index]
        if np.sqrt(((known - candidate) ** 2).mean(1)).min(initial=np.inf) < distance:
            continue
        if any(np.sqrt(((other - candidate) ** 2).mean()) < distance for other in chosen):
            continue
        if violations(family.design(case, candidate)):
            continue
        chosen.append(candidate)
        if len(chosen) == count:
            break
    while len(chosen) < count:  # too few apart: fill with perturbed best designs the check accepts
        candidate = np.clip(best[g.integers(0, len(best))] + g.normal(0, radius / 2, d), 0, 1)
        if not violations(family.design(case, candidate)):
            chosen.append(candidate)
    chosen_x = np.array(chosen)
    mean, spread = ensemble.predict(chosen_x)
    return chosen_x, mean, spread
