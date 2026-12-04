"""Prometheus text exposition (format 0.0.4) for monitor state, without a client library."""

from __future__ import annotations

from driftwatch.monitor import FeatureReport, Monitor

_STATUS_VALUE = {"insufficient": -1, "ok": 0, "warn": 1, "drift": 2}


def _label(value: str) -> str:
    return value.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def render(monitor: Monitor, reports: list[FeatureReport]) -> str:
    out: list[str] = []

    def family(name: str, help_text: str, kind: str) -> None:
        out.append(f"# HELP {name} {help_text}")
        out.append(f"# TYPE {name} {kind}")

    family("driftwatch_rows_total", "Rows accepted.", "counter")
    out.append(f"driftwatch_rows_total {monitor.rows_seen}")
    family(
        "driftwatch_rows_rejected_total",
        "Rows rejected (missing or non-finite feature).",
        "counter",
    )
    out.append(f"driftwatch_rows_rejected_total {monitor.rows_rejected}")

    gauges = [
        ("driftwatch_psi", "Population stability index vs the reference.", lambda r: r.psi),
        ("driftwatch_ks_statistic", "Two-sample KS statistic vs the reference.", lambda r: r.ks),
        ("driftwatch_ks_pvalue", "Asymptotic KS p-value.", lambda r: r.ks_pvalue),
        ("driftwatch_window_samples", "Values currently in the window.", lambda r: r.samples),
        (
            "driftwatch_status",
            "-1 insufficient data, 0 ok, 1 warn, 2 drift.",
            lambda r: _STATUS_VALUE[r.status],
        ),
    ]
    for name, help_text, get in gauges:
        family(name, help_text, "gauge")
        for r in reports:
            out.append(f'{name}{{feature="{_label(r.feature)}"}} {get(r):.6g}')
    return "\n".join(out) + "\n"
