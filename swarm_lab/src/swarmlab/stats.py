"""Small, dependency-free statistics. Undefined quantities are returned as None, never as 0."""
from __future__ import annotations

import math
import random
from collections.abc import Callable, Sequence


def mean(x: Sequence[float]) -> float | None:
    return sum(x) / len(x) if x else None


def ratio(a: float, b: float) -> float | None:
    return a / b if b else None


def phi(a: Sequence[int], b: Sequence[int]) -> float | None:
    """Pearson correlation of two binary error indicators."""
    n = len(a)
    ma, mb = sum(a) / n, sum(b) / n
    d = math.sqrt(ma * (1 - ma) * mb * (1 - mb))
    return (sum(x * y for x, y in zip(a, b, strict=True)) / n - ma * mb) / d if d else None


def kappa(a: Sequence, b: Sequence) -> float | None:
    n = len(a)
    po = sum(x == y for x, y in zip(a, b, strict=True)) / n
    pe = sum((a.count(k) / n) * (b.count(k) / n) for k in set(a) | set(b))
    return (po - pe) / (1 - pe) if pe < 1 else None


def n_eff(n: int, rho: float | None) -> float | None:
    """Kish effective sample size, assuming one common pairwise error correlation rho."""
    return None if rho is None else n / (1 + (n - 1) * rho)


def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float, float] | None:
    if not n:
        return None
    p, d = k / n, 1 + z * z / n
    c, h = p + z * z / (2 * n), z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return max(0.0, (c - h) / d), min(1.0, (c + h) / d)


def bootstrap(rows: Sequence, fn: Callable[[Sequence], float | None], b: int = 10_000, seed: int = 0) -> tuple[float, float] | None:
    """Percentile interval over independent units. Resamples where fn is undefined are dropped."""
    rng, n = random.Random(seed), len(rows)
    v = sorted(x for x in (fn([rows[rng.randrange(n)] for _ in range(n)]) for _ in range(b)) if x is not None)
    return (v[int(0.025 * len(v))], v[min(len(v) - 1, int(0.975 * len(v)))]) if v else None


def kaplan_meier(obs: Sequence[tuple[float, bool]]) -> list[tuple[float, float]]:
    """Survival curve for (time, event_observed). Undetected faults are right-censored, not treated as never."""
    s, out = 1.0, [(0.0, 1.0)]
    for t in sorted({t for t, e in obs if e}):
        at_risk = sum(x >= t for x, _ in obs)
        s *= 1 - sum(x == t and e for x, e in obs) / at_risk
        out.append((t, s))
    return out
