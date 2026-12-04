"""Two-sample drift statistics, numpy only."""

from __future__ import annotations

import math

import numpy as np
from numpy.typing import NDArray

Array = NDArray[np.float64]

_EPS = 1e-4


def bin_edges(reference: Array, bins: int = 10) -> Array:
    """Quantile edges of the reference, so each reference bin holds about the same mass.

    Duplicate edges (discrete or heavily tied features) are collapsed.
    """
    edges = np.unique(np.quantile(reference, np.linspace(0, 1, bins + 1)))
    if edges.size < 2:
        return np.array([-np.inf, np.inf])
    edges[0], edges[-1] = -np.inf, np.inf
    return edges


def histogram_fractions(values: Array, edges: Array) -> Array:
    counts, _ = np.histogram(values, bins=edges)
    return counts / max(values.size, 1)


def psi(reference: Array, current: Array, edges: Array | None = None) -> float:
    """Population stability index. Rule of thumb: <0.1 stable, 0.1-0.25 moderate, >0.25 major."""
    if reference.size == 0 or current.size == 0:
        raise ValueError("psi needs non-empty samples")
    edges = bin_edges(reference) if edges is None else edges
    p = np.clip(histogram_fractions(reference, edges), _EPS, None)
    q = np.clip(histogram_fractions(current, edges), _EPS, None)
    return float(np.sum((q - p) * np.log(q / p)))


def ks_statistic(a: Array, b: Array) -> float:
    """Two-sample Kolmogorov-Smirnov statistic: the largest gap between the two empirical CDFs."""
    if a.size == 0 or b.size == 0:
        raise ValueError("ks needs non-empty samples")
    a, b = np.sort(a), np.sort(b)
    grid = np.concatenate([a, b])
    cdf_a = np.searchsorted(a, grid, side="right") / a.size
    cdf_b = np.searchsorted(b, grid, side="right") / b.size
    return float(np.max(np.abs(cdf_a - cdf_b)))


def ks_pvalue(d: float, n: int, m: int) -> float:
    """Asymptotic p-value of the two-sample KS test (Kolmogorov distribution)."""
    en = math.sqrt(n * m / (n + m))
    lam = (en + 0.12 + 0.11 / en) * d
    if lam < 1e-9:
        return 1.0
    total = 0.0
    for k in range(1, 101):
        term = 2 * (-1) ** (k - 1) * math.exp(-2 * (k * lam) ** 2)
        total += term
        if abs(term) < 1e-12:
            break
    return float(min(max(total, 0.0), 1.0))
