"""Sliding-window drift monitor: one fixed reference, one ring buffer per feature."""

from __future__ import annotations

import threading
from collections import deque
from dataclasses import dataclass
from typing import Literal

import numpy as np

from driftwatch.stats import Array, bin_edges, ks_pvalue, ks_statistic, psi

Status = Literal["ok", "warn", "drift", "insufficient"]


@dataclass(frozen=True)
class Thresholds:
    psi_warn: float = 0.1
    psi_drift: float = 0.25
    ks_alpha: float = 0.01
    min_samples: int = 200

    def __post_init__(self) -> None:
        if not 0 < self.psi_warn < self.psi_drift:
            raise ValueError("need 0 < psi_warn < psi_drift")
        if not 0 < self.ks_alpha < 1:
            raise ValueError("ks_alpha must be in (0, 1)")
        if self.min_samples < 20:
            raise ValueError("min_samples must be at least 20")


@dataclass(frozen=True)
class FeatureReport:
    feature: str
    status: Status
    psi: float
    ks: float
    ks_pvalue: float
    samples: int


class Monitor:
    """Compares the most recent `window` values of each feature with a reference sample.

    A feature is `drift` when PSI exceeds the drift threshold, or when the KS test rejects at
    `ks_alpha` and PSI is at least at the warning level (KS alone is too sensitive on big windows).
    """

    def __init__(
        self,
        reference: dict[str, Array],
        window: int = 1000,
        thresholds: Thresholds | None = None,
    ) -> None:
        th = thresholds or Thresholds()
        if not reference:
            raise ValueError("reference has no features")
        if window < th.min_samples:
            raise ValueError("window must be at least min_samples")
        for name, values in reference.items():
            if values.size < th.min_samples:
                raise ValueError(f"reference for {name!r} has fewer than min_samples rows")
        self._ref = {k: np.asarray(v, dtype=np.float64) for k, v in reference.items()}
        self._edges = {k: bin_edges(v) for k, v in self._ref.items()}
        self._buf: dict[str, deque[float]] = {k: deque(maxlen=window) for k in self._ref}
        self._th = th
        self._lock = threading.Lock()
        self.rows_seen = 0
        self.rows_rejected = 0

    @property
    def features(self) -> list[str]:
        return list(self._ref)

    def observe(self, row: dict[str, float]) -> bool:
        """Record one row. Rows missing a feature or with a non-finite value are rejected whole."""
        try:
            values = {k: float(row[k]) for k in self._ref}
        except (KeyError, TypeError, ValueError):
            return self.reject()
        if not all(np.isfinite(v) for v in values.values()):
            return self.reject()
        with self._lock:
            for k, v in values.items():
                self._buf[k].append(v)
            self.rows_seen += 1
        return True

    def reject(self) -> bool:
        """Count a row that could not be used; always returns False."""
        with self._lock:
            self.rows_rejected += 1
        return False

    def evaluate(self) -> list[FeatureReport]:
        with self._lock:
            snapshot = {k: np.array(b, dtype=np.float64) for k, b in self._buf.items()}
        return [self._report(k, cur) for k, cur in snapshot.items()]

    def _report(self, name: str, current: Array) -> FeatureReport:
        if current.size < self._th.min_samples:
            return FeatureReport(name, "insufficient", 0.0, 0.0, 1.0, int(current.size))
        ref = self._ref[name]
        p = psi(ref, current, self._edges[name])
        d = ks_statistic(ref, current)
        pv = ks_pvalue(d, ref.size, current.size)
        if p >= self._th.psi_drift or (pv < self._th.ks_alpha and p >= self._th.psi_warn):
            status: Status = "drift"
        elif p >= self._th.psi_warn:
            status = "warn"
        else:
            status = "ok"
        return FeatureReport(name, status, p, d, pv, int(current.size))
