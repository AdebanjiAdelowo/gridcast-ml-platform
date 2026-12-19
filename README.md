# GridCast ML Platform

An end-to-end MLOps project built around a 24-hour electricity demand forecaster. A LightGBM model is
trained, tracked and registered in MLflow, served through FastAPI with Prometheus metrics, packaged as a
Docker image, deployed with Kubernetes manifests, and given GCP infrastructure as Terraform.

The forecasting logic comes from my research repo
[`electricity-demand-forecasting`](https://github.com/AdebanjiAdelowo/electricity-demand-forecasting)
(GridCast). There, Ridge and LightGBM were the strongest models on ERCOT load. This repo is about the
**platform around the model**, not about pushing accuracy further.

> **Status: phase 1 (local).** Nothing here has been applied to a cloud account. The Terraform passes
> `terraform validate` but has never been planned or applied against GCP. The training data is
> **synthetic** (a seeded ERCOT-like generator), so the accuracy numbers below say nothing about real-grid
> performance.

## Architecture

```
            ┌──────────────── training (local now, Vertex AI Pipelines in phase 2) ───────────────┐
 data ──►   │ features ─► 24 direct LightGBM models ─► backtest vs seasonal naive ─► quality gate   │
(synthetic  │                                   │                                     │            │
 or CSV)    │                      MLflow run (params, metrics, metadata)   register + @candidate  │
            └─────────────────────────────────────────────────────────────────────────────────────┘
                                                                          │ export bundle
                                                                          ▼
   Docker image (FastAPI + LightGBM, no MLflow) ─► Artifact Registry ─► GKE Autopilot (Deployment/Service/HPA)
          /predict  /health  /metrics ─► Prometheus                         or Vertex AI endpoint
```

## What works now (verified locally)

| Piece | Where | How it was checked |
|---|---|---|
| Python package, `src/` layout, uv venv + `uv.lock` (Python 3.12) | `pyproject.toml`, `src/gridcast_platform/` | `uv sync --frozen --all-extras` |
| Leakage-safe features (demand lags ≤168 h + calendar at target time) | `features.py` | unit test: changing the future does not change features |
| Direct multi-horizon LightGBM (one model per h = 1..24), deterministic | `model.py` | unit test: two fits give identical forecasts |
| Backtest vs seasonal-naive baseline and a **quality gate** that blocks registration | `train.py` | test: an impossible gate registers nothing and tags the run `rejected` |
| MLflow tracking + Model Registry (local SQLite store), alias `@candidate` | `train.py`, `pyfunc.py` | test: the registered pyfunc and the exported bundle give identical forecasts |
| FastAPI `POST /predict`, `GET /health`, Prometheus `GET /metrics` | `serve/app.py` | API tests + container smoke test |
| Multi-stage Dockerfile: non-root, healthcheck, no MLflow in the runtime | `Dockerfile` | `docker build` + `curl` against the running container |
| K8s Deployment, Service, HPA (+ SA, PDB) with kustomize, kind overlay | `k8s/` | `kubeconform -strict` (6/6 valid); deployed on kind v0.33.0: 2/2 pods Ready, `/health` + `/predict` via the Service, HPA reading CPU via metrics-server |
| Terraform for GCP: Artifact Registry, GCS bucket, GKE Autopilot, optional Vertex AI endpoint, service accounts, Workload Identity | `infra/terraform/` | `terraform fmt -check` + `terraform validate` |
| GitHub Actions: lint, tests, image build + smoke test, Terraform validate, manifest check | `.github/workflows/ci.yml` | written but **not yet run on GitHub** (no remote has been pushed) |
| 23 offline, CPU-only, seeded pytest tests | `tests/` | `uv run pytest` (~15 s) |

**Not yet verified:** an HPA scale-up under load, `terraform plan` or `apply` (no GCP credentials are used by design), and the CI workflow running on GitHub.

### Example backtest (synthetic data, so a smoke test of the pipeline and not a result)

With 730 synthetic days, a 28-day holdout, hourly origins and all 24 horizons: MAE ≈ 850 MW
(MAPE ≈ 1.9 %), against ≈ 1,700 MW for the same-hour-last-week baseline. That is a skill of about 0.50.
Real ERCOT results are in the source research repo.

## Quickstart

```bash
make install        # uv sync --all-extras into .venv (project-local)
make test           # 23 tests, offline
make train          # trains, logs to ./mlflow.db, registers gridcast-demand-24h, exports ./model
make serve          # FastAPI on :8000 using ./model
make mlflow-ui      # browse runs and the registry on :5000
make image          # docker build -t gridcast-serving:local .
make tf-validate    # terraform fmt/init -backend=false/validate (no cloud calls beyond provider download)
```

Example request (at least 169 hourly values, oldest first, with `end_time` = the hour ending of the last value):

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"end_time":"2024-06-01T12:00:00Z","demand":[41000.0, 41250.5, ...]}'
```

The response holds `origin`, `model_name`, `model_version` and 24 `forecasts` (`h`, `target_time`, `demand_mw`).

### Local Kubernetes (kind)

```bash
make kind-install                                      # kind into .tools/bin (git-ignored)
make image kind-up kind-load kind-deploy kind-smoke   # uses .tools/kubeconfig, never ~/.kube/config
make kind-down
```

`kind-up` installs metrics-server, which the HPA needs for CPU metrics.

## Design notes

- **No MLflow at serving time.** The registry holds a pyfunc, so `mlflow models serve`, Vertex AI or
  KServe can serve it. The FastAPI image loads only the raw LightGBM bundle (`gridcast-platform export`
  pulls it from the registry). This keeps the image smaller and its attack surface lower.
- **The image trains its own model** on synthetic data in a builder stage, so it is self-contained for
  demos and CI. In phase 2, the pipeline writes the approved bundle to GCS, and the image or an init
  container pulls a pinned registry version instead.
- **MLflow store.** The brief asked for a local *file* store. MLflow 3.x puts the `./mlruns` filesystem
  backend in maintenance mode and refuses it by default, so this repo uses a local SQLite file
  (`sqlite:///mlflow.db`), which is still a single local file. On GCP, the same code points at a Cloud
  SQL backend with GCS artifacts (`--tracking-uri`).
- **Shared machine.** LightGBM threads are capped by `GRIDCAST_JOBS` (default 2, and 1 in the pod).
- **Metrics.** Request counts and latency use route templates as labels, so cardinality stays bounded.
  Histograms of input demand and forecast values give a cheap first drift signal before Evidently is added.

## Phase 2 plan

1. **Kubeflow / Vertex AI Pipelines.** Wrap `split → fit → evaluate → gate → register` (already separate
   functions in `train.py`) as KFP v2 components. Compile the pipeline, run it on Vertex AI Pipelines as
   the `pipeline` service account, and store artifacts in the Terraform bucket.
2. **Remote MLflow.** Run the tracking server on Cloud Run or GKE with Cloud SQL and GCS artifacts, and
   promote models from `@candidate` to `@champion` after a shadow or canary check.
3. **CD.** Authenticate with GitHub OIDC through Workload Identity Federation (no JSON keys), push images
   to Artifact Registry tagged with the git SHA, and deploy with kustomize image overrides. Run
   `terraform plan` on PRs and apply manually.
4. **Drift monitoring with Evidently.** Run a scheduled job that compares recent request features and
   forecasts (logged to GCS or BigQuery) with the training reference, and exports drift scores to
   Prometheus or Cloud Monitoring with alerts.
5. **Automated retraining.** Start the Vertex pipeline on a drift alert or on a schedule. The quality
   gate (must beat seasonal naive, and also the current champion) decides promotion, and rollback means
   re-pointing the alias.
6. **Real data.** Use EIA-930 ERCOT hourly demand through `load_csv`, after its licence and availability
   have been checked again for this use.

## Repository layout

```
src/gridcast_platform/   data.py features.py model.py train.py pyfunc.py cli.py serve/app.py
tests/                   offline unit, training/MLflow and API tests
k8s/                     base/ (Deployment, Service, HPA, SA, PDB) + overlays/kind
infra/terraform/         GCP skeleton (validate only)
.github/workflows/ci.yml lint → test → image build/smoke; terraform + manifest validation
```

## Credits

The feature engineering and LightGBM setup are adapted and simplified from
`electricity-demand-forecasting/src/gridcast/features/{build,calendar}.py` and
`models/tabular.py` (same author, MIT licence). The changes are described in the module docstrings.
