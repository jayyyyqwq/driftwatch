"""Command line: `driftwatch demo` and `driftwatch serve`."""

from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from driftwatch.monitor import Monitor, Thresholds
from driftwatch.stats import Array

FEATURES = ("age", "income", "tenure_months")


def load_reference(path: Path) -> dict[str, Array]:
    """Read a CSV with a header row; every column must be numeric."""
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        if not reader.fieldnames:
            raise ValueError(f"{path} has no header row")
        cols: dict[str, list[float]] = {name: [] for name in reader.fieldnames}
        for line_no, row in enumerate(reader, start=2):
            for name in cols:
                try:
                    cols[name].append(float(row[name]))
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"{path}:{line_no}: column {name!r} is not numeric") from exc
    return {k: np.array(v, dtype=np.float64) for k, v in cols.items()}


def _sample(
    rng: np.random.Generator, n: int, income_shift: float, age_scale: float
) -> dict[str, Array]:
    return {
        "age": rng.normal(40, 10 * age_scale, n),
        "income": rng.lognormal(10.5 + income_shift, 0.5, n),
        "tenure_months": rng.exponential(24, n),
    }


def run_demo(seed: int = 7) -> int:
    """Stream simulated traffic whose income drifts gradually, then whose age spread widens."""
    rng = np.random.default_rng(seed)
    monitor = Monitor(
        _sample(rng, 5000, 0.0, 1.0), window=500, thresholds=Thresholds(min_samples=200)
    )
    steps = [(0.0, 1.0)] * 3 + [(0.1, 1.0), (0.25, 1.0), (0.5, 1.0), (0.5, 1.0)] + [(0.5, 1.8)] * 2
    print("driftwatch demo: reference of 5000 rows, window of 500, 500 new rows per step\n")
    print(f"{'step':>4}  " + "  ".join(f"{f:>22}" for f in FEATURES) + "   what changed")
    notes = ["nothing"] * 3 + [
        "income +10%",
        "income +25%",
        "income +50%",
        "(same)",
        "age spread x1.8",
        "(same)",
    ]
    for i, ((shift, scale), note) in enumerate(zip(steps, notes, strict=True), start=1):
        batch = _sample(rng, 500, shift, scale)
        for j in range(500):
            monitor.observe({k: float(v[j]) for k, v in batch.items()})
        cells = [f"{r.status:>7} psi={r.psi:5.3f}" for r in monitor.evaluate()]
        print(f"{i:>4}  " + "  ".join(f"{c:>22}" for c in cells) + f"   {note}")
    return 0


def run_serve(args: argparse.Namespace) -> int:
    from driftwatch.server import make_server

    reference = load_reference(Path(args.reference))
    monitor = Monitor(
        reference,
        window=args.window,
        thresholds=Thresholds(
            psi_warn=args.psi_warn, psi_drift=args.psi_drift, min_samples=args.min_samples
        ),
    )
    server = make_server(monitor, args.host, args.port)
    print(
        f"driftwatch: {len(reference)} features, window {args.window}, "
        f"listening on {args.host}:{args.port}"
    )
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="driftwatch", description="Live feature drift monitor.")
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo", help="simulate drifting traffic offline")
    d.add_argument("--seed", type=int, default=7)
    s = sub.add_parser("serve", help="serve /observe and /metrics")
    s.add_argument("--reference", required=True, help="CSV of training-time feature values")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=8000)
    s.add_argument("--window", type=int, default=1000)
    s.add_argument("--min-samples", type=int, default=200)
    s.add_argument("--psi-warn", type=float, default=0.1)
    s.add_argument("--psi-drift", type=float, default=0.25)
    args = p.parse_args(argv)
    try:
        return run_demo(args.seed) if args.cmd == "demo" else run_serve(args)
    except (ValueError, OSError) as exc:
        print(f"driftwatch: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
