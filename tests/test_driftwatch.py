import json
import threading
import urllib.error
import urllib.request

import numpy as np
import pytest

from driftwatch.cli import load_reference, main
from driftwatch.exposition import render
from driftwatch.monitor import Monitor, Thresholds
from driftwatch.server import make_server
from driftwatch.stats import ks_pvalue, ks_statistic, psi


def rng(seed: int = 0) -> np.random.Generator:
    return np.random.default_rng(seed)


def test_psi_near_zero_for_same_distribution_and_large_for_shift() -> None:
    r = rng()
    ref, same, shifted = r.normal(0, 1, 5000), r.normal(0, 1, 2000), r.normal(1.5, 1, 2000)
    assert psi(ref, same) < 0.05
    assert psi(ref, shifted) > 0.5


def test_psi_handles_constant_reference() -> None:
    assert psi(np.ones(300), np.ones(300)) == pytest.approx(0.0)


def test_ks_matches_known_value() -> None:
    a, b = np.array([1.0, 2.0, 3.0, 4.0]), np.array([3.0, 4.0, 5.0, 6.0])
    assert ks_statistic(a, b) == pytest.approx(0.5)


def test_ks_pvalue_is_small_for_big_gap_and_one_for_none() -> None:
    assert ks_pvalue(0.0, 500, 500) == 1.0
    assert ks_pvalue(0.3, 500, 500) < 1e-6


def test_ks_pvalue_agrees_with_scipy_if_installed() -> None:
    scipy_stats = pytest.importorskip("scipy.stats")
    r = rng(1)
    a, b = r.normal(0, 1, 800), r.normal(0.15, 1, 600)
    expected = scipy_stats.ks_2samp(a, b, method="asymp")
    assert ks_statistic(a, b) == pytest.approx(expected.statistic)
    assert ks_pvalue(expected.statistic, 800, 600) == pytest.approx(
        expected.pvalue, rel=0.05, abs=1e-4
    )


def make_monitor() -> Monitor:
    r = rng(2)
    return Monitor({"x": r.normal(0, 1, 3000), "y": r.normal(5, 2, 3000)}, window=400)


def feed(m: Monitor, x: np.ndarray, y: np.ndarray) -> None:
    for a, b in zip(x, y, strict=True):
        m.observe({"x": float(a), "y": float(b)})


def test_insufficient_until_min_samples() -> None:
    m = make_monitor()
    feed(m, rng(3).normal(0, 1, 50), rng(4).normal(5, 2, 50))
    assert {r.status for r in m.evaluate()} == {"insufficient"}


def test_detects_drift_on_one_feature_only() -> None:
    m = make_monitor()
    feed(m, rng(5).normal(2, 1, 400), rng(6).normal(5, 2, 400))
    status = {r.feature: r.status for r in m.evaluate()}
    assert status == {"x": "drift", "y": "ok"}


def test_window_forgets_old_values() -> None:
    m = make_monitor()
    feed(m, rng(7).normal(3, 1, 400), rng(8).normal(5, 2, 400))
    feed(m, rng(9).normal(0, 1, 400), rng(10).normal(5, 2, 400))
    assert {r.status for r in m.evaluate()} == {"ok"}


def test_bad_rows_are_rejected_whole() -> None:
    m = make_monitor()
    assert not m.observe({"x": 1.0})
    assert not m.observe({"x": float("nan"), "y": 1.0})
    assert not m.observe({"x": "abc", "y": 1.0})
    assert m.observe({"x": 1.0, "y": 1.0})
    assert (m.rows_seen, m.rows_rejected) == (1, 3)
    assert all(r.samples == 1 for r in m.evaluate())


def test_invalid_configuration_is_refused() -> None:
    with pytest.raises(ValueError):
        Thresholds(psi_warn=0.3, psi_drift=0.2)
    with pytest.raises(ValueError):
        Monitor({"x": rng().normal(0, 1, 50)})


def test_exposition_has_one_series_per_feature() -> None:
    m = make_monitor()
    text = render(m, m.evaluate())
    assert 'driftwatch_psi{feature="x"}' in text
    assert 'driftwatch_status{feature="y"} -1' in text
    assert "driftwatch_rows_total 0" in text


def call(url: str, body: object | None = None) -> tuple[int, str]:
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method="POST" if data else "GET")
    try:
        with urllib.request.urlopen(req, timeout=5) as resp:
            return resp.status, resp.read().decode()
    except urllib.error.HTTPError as err:
        return err.code, err.read().decode()


def test_http_roundtrip() -> None:
    m = make_monitor()
    server = make_server(m, "127.0.0.1", 0)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    base = f"http://127.0.0.1:{server.server_address[1]}"
    try:
        assert call(f"{base}/healthz")[0] == 200
        code, body = call(f"{base}/observe", {"rows": [{"x": 1, "y": 2}, {"x": 1}, 5]})
        assert code == 200 and json.loads(body) == {"accepted": 1, "rejected": 2}
        assert call(f"{base}/observe", 5)[0] == 400
        code, text = call(f"{base}/metrics")
        assert code == 200 and "driftwatch_rows_total 1" in text
        assert call(f"{base}/missing")[0] == 404
    finally:
        server.shutdown()
        server.server_close()


def test_load_reference_validates(tmp_path) -> None:
    good = tmp_path / "ref.csv"
    good.write_text("a,b\n1,2\n3,4\n")
    assert load_reference(good)["b"].tolist() == [2.0, 4.0]
    bad = tmp_path / "bad.csv"
    bad.write_text("a\nx\n")
    with pytest.raises(ValueError, match="not numeric"):
        load_reference(bad)


def test_demo_reports_drift(capsys) -> None:
    assert main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "drift" in out and "income +50%" in out
