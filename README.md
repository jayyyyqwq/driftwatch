# DriftWatch

A lightweight service for monitoring numeric feature drift with PSI and KS.

In a local HTTP run, the service accepted 500 observations with doubled income values. Its metrics endpoint reported income PSI of 1.71 and a drift status for income.

## Quickstart

The demo feeds progressively shifted data through the same detector used by the HTTP service.

```sh
uv sync --locked
uv run --locked driftwatch demo
```

Run `bash run.sh` for checks followed by the demo.

A small service that watches the features your model receives in production and tells you when they stop looking like the data it was trained on. It keeps a sliding window per feature, compares it with a reference sample using PSI and the Kolmogorov-Smirnov test, and exposes the results to Prometheus and Grafana.

```mermaid
flowchart LR
    A[Model service] -- POST /observe --> W[(Sliding window per feature)]
    R[Reference CSV] --> M{Monitor}
    W --> M
    M -- PSI + KS + status --> X[/metrics]
    X --> P[Prometheus]
    P --> G[Grafana]
    P --> AL[FeatureDrift alert]
```

[Windowed drift evaluation](src/driftwatch/monitor.py) · [Detector and HTTP checks](tests/test_driftwatch.py)

## Demo output

![Feature drift statuses as synthetic income and age distributions shift](docs/images/demo.png)

Live Prometheus endpoint after 500 local observations with doubled income values.

![Live Prometheus endpoint after 500 local observations with doubled income values.](docs/images/http.png)

## Why

Accuracy needs labels, and labels arrive late or never. Input drift is visible immediately. A shifted income distribution or a sensor that starts reporting in different units shows up in the features days before it shows up in a metric.

## How a feature is judged

| Signal | Meaning |
|---|---|
| PSI < 0.1 | stable |
| 0.1 <= PSI < 0.25 | `warn` |
| PSI >= 0.25 | `drift` |
| KS test rejects at alpha (default 0.01) **and** PSI >= 0.1 | `drift` |
| fewer than `min-samples` values in the window | `insufficient` (never alerts) |

Bins are quantiles of the reference, so every reference bin holds about the same mass and heavy tails do not dominate. KS alone is not enough to alert on: with large windows it flags differences nobody cares about, so it only escalates a feature that PSI already considers moved.

## Try it offline

```text
step                     age                  income           tenure_months   what changed
   3            ok psi=0.014            ok psi=0.007            ok psi=0.012   nothing
   4            ok psi=0.023            ok psi=0.050            ok psi=0.022   income +10%
   5            ok psi=0.017         drift psi=0.265            ok psi=0.018   income +25%
   8         drift psi=0.303         drift psi=0.976            ok psi=0.018   age spread x1.8
```

A 10% income shift stays under the warning line; a 25% shift is flagged; a wider spread in `age` is caught even though its mean never moves.

## Run the service

```bash
uv run driftwatch serve --reference examples/reference.csv --port 8000
curl -X POST localhost:8000/observe -d '{"rows":[{"age":41,"income":38000,"tenure_months":12}]}'
curl localhost:8000/status
```

`/observe` takes one row, a list of rows, or `{"rows": [...]}`. A row missing a feature, or holding a non-numeric or non-finite value, is rejected whole and counted in `driftwatch_rows_rejected_total`; partial rows would skew the windows. Bodies are limited to 1 MiB and 10,000 rows.

With Docker (Prometheus on :9090, Grafana on :3000 with a provisioned dashboard):

```bash
docker compose --profile demo up --build
```

The `demo` profile starts a traffic generator whose income distribution drifts every 30 seconds.

## Live alert lifecycle

Prometheus 2.54.1 scraped a local DriftWatch service every five seconds and evaluated the [production alert rule](deploy/alerts.yml) every five seconds. The service received three batches of 500 observations: the first 500 reference rows, the same rows with income doubled, and finally the original rows again. Each batch completely replaced the rolling window.

| Elapsed time | Scraped income status | FeatureDrift state |
| ---: | ---: | --- |
| 7.2 s | 0 | Inactive at baseline |
| 13.3 s | 2 | Pending after the shift |
| 612.7 s | 2 | Firing after the ten-minute hold |
| 617.8 s | 0 | Inactive after recovery |

Times are first observations from a one-second poll of the Prometheus query and alerts APIs. The service retained the shifted window during the hold. The last batch cleared the alert on the next scrape and evaluation.

With the Prometheus 2.54.1 executable on your PATH, run the [loopback experiment](examples/alert_cycle.py) from the repository root. Allow about eleven minutes.

```sh
uv run --locked python examples/alert_cycle.py
```

## Metrics

`driftwatch_psi`, `driftwatch_ks_statistic`, `driftwatch_ks_pvalue`, `driftwatch_window_samples`, `driftwatch_status` (-1 waiting, 0 ok, 1 warn, 2 drift), all labelled by `feature`, plus `driftwatch_rows_total` and `driftwatch_rows_rejected_total`. `deploy/alerts.yml` fires `FeatureDrift` after 10 minutes in `drift`.

## Layout

```
src/driftwatch/stats.py       PSI, KS statistic and p-value (numpy only)
src/driftwatch/monitor.py     windows, thresholds, per-feature status
src/driftwatch/exposition.py  Prometheus text format
src/driftwatch/server.py      stdlib HTTP server
src/driftwatch/cli.py         demo and serve
deploy/                       Prometheus, alert rule, Grafana provisioning and dashboard
examples/traffic.py           reference generator and drifting traffic sender
```

## Testing

```bash
uv run pytest
```

The KS p-value is checked against SciPy when it is installed (a dev dependency only; the runtime needs numpy alone).

## Limits

- Numeric features only. Categorical features need a different statistic (chi-square or PSI over categories).
- Univariate: two features that move together while each looks normal are not detected.
- The window is the last N rows, not a time window, so a quiet service looks at old data.
- State is in memory. A restart empties the windows (status returns to `insufficient` until they refill).
- The alert rule was exercised with a standalone Prometheus server. The Docker Compose stack and Grafana dashboard still need a deployment test.

## Licence

MIT.
