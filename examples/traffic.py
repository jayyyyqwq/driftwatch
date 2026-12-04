"""Generate a reference CSV, or post slowly drifting traffic to a running driftwatch.

python examples/traffic.py reference examples/reference.csv
python examples/traffic.py send http://localhost:8000
"""

from __future__ import annotations

import csv
import json
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np

FEATURES = ("age", "income", "tenure_months")


def sample(rng: np.random.Generator, n: int, income_shift: float = 0.0) -> dict[str, np.ndarray]:
    return {
        "age": rng.normal(40, 10, n),
        "income": rng.lognormal(10.5 + income_shift, 0.5, n),
        "tenure_months": rng.exponential(24, n),
    }


def write_reference(path: Path, rows: int = 5000) -> None:
    data = sample(np.random.default_rng(1), rows)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(FEATURES)
        writer.writerows(zip(*(data[f] for f in FEATURES), strict=True))


def send(base: str, batch: int = 100, pause: float = 1.0) -> None:
    rng = np.random.default_rng()
    started = time.monotonic()
    while True:
        # Income drifts upward by 0.1 (log scale) every 30 seconds.
        shift = 0.1 * int((time.monotonic() - started) // 30)
        data = sample(rng, batch, shift)
        rows = [{f: float(data[f][i]) for f in FEATURES} for i in range(batch)]
        req = urllib.request.Request(
            f"{base}/observe",
            data=json.dumps({"rows": rows}).encode(),
            headers={"Content-Type": "application/json"},
        )
        urllib.request.urlopen(req, timeout=5).read()
        time.sleep(pause)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "reference":
        write_reference(Path(sys.argv[2]))
    elif len(sys.argv) == 3 and sys.argv[1] == "send":
        send(sys.argv[2])
    else:
        raise SystemExit(__doc__)
