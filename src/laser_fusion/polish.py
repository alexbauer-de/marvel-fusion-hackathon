"""Polish a design locally on the scoring cells: finite-difference gradients with a line search, or a pattern search,
both moving in a family's unit cube and evaluating each round's points at once.

A polisher holds the current point and its value and proposes a round of points; the caller evaluates them, in
parallel, and tells the polisher their values. Neither method needs anything of MULTI-IFE: values are any function to
maximise, so the methods are tested on smooth functions alone.
"""

import math
from collections import deque
from dataclasses import dataclass, field

import numpy as np


def clip(u: np.ndarray) -> np.ndarray:
    return np.clip(np.asarray(u, dtype=np.float64), 0.0, 1.0)


@dataclass
class Gradient:
    """Finite differences in every coordinate, then a line search of `line_points` step lengths along the gradient.

    `step` is the difference step in the unit cube; `central` takes x ± step, else x + step against the centre, one-sided
    at a bound either way. The line search's lengths run geometrically from `alpha_low` to `alpha_high`; a line search
    that finds nothing better shrinks the range fourfold, one that does centres the next range on the length it took.
    """

    x: np.ndarray
    fx: float
    step: float = 0.01
    central: bool = True
    line_points: int = 15
    alpha_low: float = 0.003
    alpha_high: float = 0.3
    phase: str = "gradient"
    gradient: np.ndarray | None = None
    iterations: int = 0
    _points: list = field(default_factory=list)
    _kinds: list = field(default_factory=list)

    def propose(self) -> tuple[list[np.ndarray], list[str]]:
        """The next round's points and their kinds."""
        points, kinds = [], []
        if self.phase == "gradient":
            for i in range(len(self.x)):
                for sign in ((1, -1) if self.central else (1,)):
                    point = self.x.copy()
                    point[i] += sign * self.step
                    if point[i] > 1.0 or point[i] < 0.0:  # one-sided at a bound
                        point[i] = self.x[i] - sign * self.step
                    points.append(clip(point))
                    kinds.append(f"difference:{i}:{sign:+d}")
        else:
            direction = self.gradient / max(np.linalg.norm(self.gradient), 1e-300)
            for alpha in np.geomspace(self.alpha_low, self.alpha_high, self.line_points):
                points.append(clip(self.x + alpha * direction))
                kinds.append(f"line:{alpha:.5f}")
        self._points, self._kinds = points, kinds
        return points, kinds

    def tell(self, values: list[float]) -> bool:
        """Take the round's values; return whether the current point improved."""
        values = np.asarray(values, dtype=np.float64)
        best = int(np.argmax(values))
        improved = values[best] > self.fx
        if self.phase == "gradient":
            n = len(self.x)
            gradient = np.zeros(n)
            # Central differences pair the two sides; forward ones compare with the centre.
            for i in range(n):
                sides = [(p[i] - self.x[i], v) for p, k, v in zip(self._points, self._kinds, values)
                         if int(k.split(":")[1]) == i and p[i] != self.x[i]]
                if len(sides) == 2 and sides[0][0] * sides[1][0] < 0:
                    (d1, v1), (d2, v2) = sides
                    gradient[i] = (v1 - v2) / (d1 - d2)
                elif sides:
                    d, v = sides[0]
                    gradient[i] = (v - self.fx) / d
            self.gradient = gradient
            if improved:  # a difference point beat the centre: take it, and search along the gradient from there
                self.x, self.fx = self._points[best], float(values[best])
            if np.linalg.norm(gradient) > 0:
                self.phase = "line"
            return bool(improved)
        # The line search.
        alphas = np.geomspace(self.alpha_low, self.alpha_high, self.line_points)
        if improved:
            self.x, self.fx = self._points[best], float(values[best])
            taken = alphas[best]
            self.alpha_low, self.alpha_high = max(taken / 10, self.step / 3), min(taken * 10, 1.0)
        else:
            self.alpha_high = max(self.alpha_high / 4, self.alpha_low * 2)
            self.alpha_low = max(self.alpha_low / 4, 1e-4)
        self.phase = "gradient"
        self.iterations += 1
        return bool(improved)


@dataclass
class Pattern:
    """A compass search: each round polls up to `width` of the 2n directions at the current step, those that improved
    last first and the rest in turn, plus a pattern move along the last successful step; it moves to the best point
    found, doubling the step, or halves the step after a round without one."""

    x: np.ndarray
    fx: float
    width: int = 15
    step: float = 0.05
    min_step: float = 0.002
    max_step: float = 0.2
    last_move: np.ndarray | None = None
    rounds: int = 0
    directions: deque = field(default_factory=deque)
    _points: list = field(default_factory=list)
    _kinds: list = field(default_factory=list)
    _polled: list = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.directions:
            self.directions = deque((i, sign) for i in range(len(self.x)) for sign in (1, -1))

    def propose(self) -> tuple[list[np.ndarray], list[str]]:
        points, kinds, polled = [], [], []
        if self.last_move is not None and np.linalg.norm(self.last_move) > 0:
            for factor in (1.0, 2.0):
                points.append(clip(self.x + factor * self.last_move))
                kinds.append(f"pattern:{factor:g}")
                polled.append(None)
        for _ in range(len(self.directions)):
            if len(points) >= self.width:
                break
            i, sign = self.directions.popleft()
            point = self.x.copy()
            point[i] = min(1.0, max(0.0, point[i] + sign * self.step))
            if point[i] == self.x[i]:  # at its bound: nothing to poll
                self.directions.append((i, sign))
                continue
            points.append(point)
            kinds.append(f"poll:{i}:{sign:+d}")
            polled.append((i, sign))
        self._points, self._kinds, self._polled = points, kinds, polled
        return points, kinds

    def tell(self, values: list[float]) -> bool:
        values = np.asarray(values, dtype=np.float64)
        self.rounds += 1
        best = int(np.argmax(values)) if len(values) else -1
        improved = best >= 0 and values[best] > self.fx
        winner = self._polled[best] if improved else None
        # Polled directions go to the back, the winner to the front.
        for direction in self._polled:
            if direction is not None and direction != winner:
                self.directions.append(direction)
        if improved:
            if winner is not None:
                self.directions.appendleft(winner)
            self.last_move = self._points[best] - self.x
            self.x, self.fx = self._points[best], float(values[best])
            self.step = min(self.step * 2, self.max_step)
        else:
            self.last_move = None
            self.step = max(self.step / 2, self.min_step)
        return bool(improved)


def make(arm: str, x: np.ndarray, fx: float, width: int, step: float = 0.01, central: bool = True):
    """The polisher of an arm, `gradient` or `pattern`, from a point and its value."""
    if arm in ("gradient", "climb"):
        return Gradient(clip(x), fx, step=step, central=central, line_points=width)
    if arm == "pattern":
        return Pattern(clip(x), fx, width=width)
    raise ValueError(f"unknown arm {arm}")


def central_differences(values: dict[tuple[int, float, int], float]) -> dict[tuple[int, float], float]:
    """Central differences from a step scan's values keyed by (coordinate, step, side), side ±1."""
    found = {}
    for (i, h, side), value in values.items():
        if side == 1 and (i, h, -1) in values:
            found[(i, h)] = (value - values[(i, h, -1)]) / (2 * h)
    return found


def choose_step(differences: dict[tuple[int, float], float], steps: list[float]) -> float:
    """The smallest step whose central differences agree in sign with the next larger step's on every coordinate, else
    the largest step."""
    coordinates = sorted({i for i, _ in differences})
    steps = sorted(steps)
    for small, large in zip(steps, steps[1:]):
        if all(math.copysign(1, differences.get((i, small), 0.0)) == math.copysign(1, differences.get((i, large), 0.0))
               for i in coordinates):
            return small
    return steps[-1]
