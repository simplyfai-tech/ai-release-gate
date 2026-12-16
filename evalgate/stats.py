"""Statistics for paired comparisons on small golden sets. Stdlib only, deterministic.

Golden sets are small (tens to hundreds of cases), so EvalGate reports uncertainty instead of just a delta:
- paired bootstrap confidence interval of the mean per-case difference (any metric)
- McNemar's exact test on pass/fail metrics (only the cases that flipped carry information)
- Cohen's kappa for judge-vs-human agreement
"""
from __future__ import annotations

import random
from math import comb


def paired_bootstrap_ci(deltas: list[float], iters: int = 4000, level: float = 0.95, seed: int = 0) -> tuple[float, float]:
    """Percentile CI for the mean of paired per-case deltas (candidate - baseline)."""
    if not deltas:
        return (float("nan"), float("nan"))
    rng = random.Random(seed)
    n = len(deltas)
    means = sorted(sum(deltas[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    lo = means[int((1 - level) / 2 * iters)]
    hi = means[min(iters - 1, int((1 + level) / 2 * iters))]
    return (round(lo, 4), round(hi, 4))


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact McNemar p-value. b = pass->fail flips, c = fail->pass flips."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return round(min(1.0, p), 4)


def cohens_kappa(a: list, b: list) -> float:
    """Agreement between two raters beyond chance. 1 = perfect, 0 = chance, <0 = worse than chance."""
    if len(a) != len(b) or not a:
        raise ValueError("need two equal-length, non-empty label lists")
    labels = sorted(set(a) | set(b), key=str)
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(l) / n) * (b.count(l) / n) for l in labels)
    return 1.0 if pe == 1 else round((po - pe) / (1 - pe), 4)


def is_binary(values: list[float]) -> bool:
    return all(v in (0.0, 1.0) for v in values)
