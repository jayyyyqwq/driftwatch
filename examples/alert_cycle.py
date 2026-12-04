"""Exercise the shipped alert through its ten-minute hold using a local Prometheus binary."""

import argparse
import json
import os
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from urllib.error import URLError
from urllib.parse import urlencode
from urllib.request import Request, urlopen

from driftwatch.cli import load_reference
from driftwatch.monitor import Monitor
from driftwatch.server import make_server

ROOT = Path(__file__).resolve().parents[1]


def run(prometheus: str) -> None:
    reference = load_reference(ROOT / "examples/reference.csv")
    rows = [{key: float(values[i]) for key, values in reference.items()} for i in range(500)]
    server = make_server(Monitor(reference, window=500), "127.0.0.1", 0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    service = f"127.0.0.1:{server.server_port}"

    def observe(multiplier: float) -> None:
        batch = [dict(row, income=row["income"] * multiplier) for row in rows]
        request = Request(
            f"http://{service}/observe",
            data=json.dumps(batch).encode(),
            headers={"Content-Type": "application/json"},
        )
        with urlopen(request, timeout=5) as response:
            if json.load(response) != {"accepted": 500, "rejected": 0}:
                raise RuntimeError("Unexpected observation counts")

    try:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            rule = (ROOT / "deploy/alerts.yml").as_posix()
            config = folder / "prometheus.yml"
            config.write_text(
                "global:\n  scrape_interval: 5s\n  evaluation_interval: 5s\n"
                f"rule_files: [{json.dumps(rule)}]\nscrape_configs:\n  - job_name: driftwatch\n"
                f"    static_configs:\n      - targets: ['{service}']\n",
                encoding="utf-8",
            )
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                address = f"127.0.0.1:{sock.getsockname()[1]}"
            proc = subprocess.Popen(
                [
                    prometheus,
                    f"--config.file={config}",
                    f"--web.listen-address={address}",
                    f"--storage.tsdb.path={folder / 'data'}",
                    "--log.level=error",
                ],
                env=dict(os.environ, GOMAXPROCS="1"),
            )
            start = time.monotonic()

            def wait_for(state: str, timeout: int) -> None:
                deadline = time.monotonic() + timeout
                while time.monotonic() < deadline:
                    if proc.poll() is not None:
                        raise RuntimeError("Prometheus exited before the check finished")
                    try:
                        base = f"http://{address}/api/v1/"
                        query = urlencode({"query": 'driftwatch_status{feature="income"}'})
                        with urlopen(base + "query?" + query, timeout=3) as response:
                            series = json.load(response)["data"]["result"]
                        with urlopen(base + "alerts", timeout=3) as response:
                            alerts = json.load(response)["data"]["alerts"]
                        active = [
                            a["state"]
                            for a in alerts
                            if a["labels"]["feature"] == "income"
                            and a["labels"]["alertname"] == "FeatureDrift"
                        ]
                        expected = 0 if state == "inactive" else 2
                        if (
                            len(series) == 1
                            and float(series[0]["value"][1]) == expected
                            and active == ([] if state == "inactive" else [state])
                        ):
                            print(
                                f"{time.monotonic() - start:.1f}s income={expected} {state}",
                                flush=True,
                            )
                            return
                    except (URLError, TimeoutError):
                        pass
                    time.sleep(1)
                raise TimeoutError(f"Did not observe {state}")

            try:
                observe(1)
                wait_for("inactive", 60)
                observe(2)
                wait_for("pending", 45)
                wait_for("firing", 650)
                observe(1)
                wait_for("inactive", 45)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--prometheus", default="prometheus", help="Prometheus executable")
    run(parser.parse_args().prometheus)
