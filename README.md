# GridCast ML Platform

An end-to-end MLOps project built around a 24-hour electricity demand forecaster: training as a Kubeflow
pipeline, MLflow tracking and a model registry with champion/challenger promotion, FastAPI serving with
Prometheus metrics, drift monitoring with Evidently, automated retraining, Kubernetes manifests, GCP
infrastructure as Terraform, and GitHub Actions for CI/CD.

The forecasting logic comes from my research repo
[`electricity-demand-forecasting`](https://github.com/AdebanjiAdelowo/electricity-demand-forecasting)
(GridCast). There, Ridge and LightGBM were the strongest models on ERCOT load. This repo is about the
**platform around the model**, not about pushing accuracy further.

> **Status: built and verified locally; never deployed to a cloud account.** Everything that can run on one
> machine was run: tests, Docker, a kind cluster, the Kubeflow pipeline (local runner), and the
> Prometheus/MLflow stack. The GCP parts (Terraform, Vertex AI submission, CD to GKE) are written and
> statically validated, but have never been planned, applied or executed. The data is **synthetic** (a seeded
> ERCOT-like generator), so the accuracy numbers say nothing about real-grid performance.

## Architecture

```
 ┌─────────── training: Kubeflow pipeline (local runner now; Vertex AI Pipelines) ──────────────┐
 │ ingest ─► validate data ─► train (24 direct LightGBM) ─► backtest vs seasonal naive          │
 │                                                             │ gate: beats baseline?          │
 │                                     register in MLflow (@candidate) ─► champion/challenger   │
 └──────────────────────────────────────────────────────────────┬──────────────────────────────┘
                                                                 │ @champion bundle (+ reference profile)
                                                                 ▼
  FastAPI /predict /health /metrics ──► prediction log (JSONL) ──► drift monitor (Evidently, daily)
        │ Prometheus scrape                                          │ live MAE vs actuals, model age
        ▼                                                            ▼
  Prometheus ◄── Pushgateway ◄──────────────────────────────── decision: retrain? ─► retrain job
  alerts + Grafana                                                               (or the pipeline)
```

## What exists and how it was checked

### Phase 1: train, register, serve, deploy

| Piece | Where | Check |
|---|---|---|
| Python package, `src/` layout, uv venv + `uv.lock` (Python 3.12) | `pyproject.toml` | `uv sync --frozen --all-extras` |
| Leakage-safe features (demand lags ≤168 h + calendar at target time) | `features.py` | test: changing the future does not change features |
| Direct multi-horizon LightGBM (h = 1..24), deterministic, optional recency weights | `model.py` | test: two fits give identical forecasts |
| Backtest vs seasonal naive and a **quality gate** that blocks registration | `train.py` | test: an impossible gate registers nothing |
| MLflow tracking + Model Registry (local SQLite or MLflow server) | `train.py`, `pyfunc.py` | test: registered pyfunc and exported bundle agree |
| FastAPI `POST /predict`, `GET /health`, Prometheus `GET /metrics` | `serve/app.py` | API tests + container smoke test |
| Multi-stage Dockerfile: serving image (no MLflow) + `pipeline` ops image | `Dockerfile` | both build; container smoke tests |
| K8s Deployment, Service, HPA, ServiceAccount, PDB; kind and GKE overlays | `k8s/` | kubeconform `-strict`; deployed on kind 0.33 |
| Terraform: Artifact Registry, GCS, GKE Autopilot, Vertex endpoint, IAM | `infra/terraform/` | `terraform validate` |

### Phase 2: pipelines, monitoring, retraining, CD

| Piece | Where | Check |
|---|---|---|
| **Kubeflow (KFP v2) training pipeline**: ingest → validate → train → evaluate → `dsl.If(gate)` → register + champion/challenger | `pipeline/training.py`, compiled spec in `pipelines/` | compiled; **run end to end with KFP's local runner** (tests cover both the pass and the gate-rejects path) |
| Vertex AI submission (`pipeline submit-vertex`) | `pipeline/training.py`, `.github/workflows/pipeline.yml` | written, **not run** (billable) |
| Data validation step (gaps, missing, non-positive, jumps) that fails the run | `data.py::quality_report` | tests |
| **Prediction logging** from the API (JSONL per day, never fails a forecast) | `monitoring/prediction_log.py` | tests; ran in the kind cluster and in Docker |
| **Drift monitoring with Evidently** against a season-matched reference stored in the model bundle; HTML report + JSON | `monitoring/drift.py`, `monitoring/features.py` | tests; ran as a k8s CronJob on kind and in Docker |
| Live accuracy of served forecasts vs actuals | `monitoring/drift.py::forecast_accuracy` | tests; local loop |
| **Retrain policy**: live-MAE degradation, model age, optional drift | `retrain.py::decide` | tests |
| **Champion/challenger** on a window neither model trained on; `@champion` alias; tagged decisions; `rollback` | `retrain.py` | tests; local loop; k8s retrain CronJob on kind |
| Kustomize `mlops` component: log volume, daily drift CronJob, weekly retrain CronJob | `k8s/components/mlops/` | **ran both Jobs on kind** |
| Prometheus config + 7 alert rules, Pushgateway for batch jobs, Grafana dashboard | `observability/` | `promtool` OK; **stack ran**: Prometheus scraped serving, drift metrics arrived via the Pushgateway, `GridcastInputDrift` fired |
| MLflow tracking server (compose) | `docker-compose.yml` | ran; retrain job registered v1 with `@champion` through it |
| Terraform: GitHub OIDC **Workload Identity Federation**, deployer SA, optional **Cloud Run MLflow + Cloud SQL + Secret Manager** | `infra/terraform/cicd.tf`, `mlflow.tf` | `terraform validate` only |
| CD: build/push both images, deploy to GKE with rollout undo on failure; weekly Vertex pipeline | `.github/workflows/cd.yml`, `pipeline.yml` | written, **never run** (no remote; jobs skip until GCP repo variables exist) |

**Tests:** 45 offline, CPU-only, seeded tests (`uv run pytest`, about 1 minute, including two local
pipeline runs).

**Not verified:** anything on GCP (`terraform plan/apply`, Vertex AI, GKE, Cloud Run MLflow); the GitHub
Actions workflows themselves; an HPA scale-up under load; the Grafana UI (the dashboard JSON is
provisioned but the image was not pulled, to save disk on a shared machine). The CronJob images on kind
were one build behind the final code (the last changes were the season-matched reference and drift as
a warning, tested locally and in Docker).

## Quickstart

```bash
make install        # uv sync --all-extras into .venv (project-local)
make test           # 45 tests, offline
make train          # train on synthetic data, log to ./mlflow.db, register, export ./model
make serve          # FastAPI on :8000 using ./model
make pipeline-local # the Kubeflow pipeline, every component as a local subprocess
make demo-loop      # closed loop: train → serve → drift arrives → monitor → retrain → champion/challenger
```

Observability stack (Docker):

```bash
make image image-pipeline
make stack-up            # serving :8000, MLflow :5001, Prometheus :9090, Pushgateway :9091 (GRAFANA=1 adds :3000)
make stack-traffic       # two weeks of hourly-ish requests
make stack-monitor       # Evidently drift → Pushgateway → Prometheus alerts
make stack-down
```

Local Kubernetes with the MLOps CronJobs:

```bash
make kind-install image image-pipeline kind-up kind-load kind-load-pipeline kind-deploy
make kind-mlops-smoke    # traffic, then run the drift and retrain CronJobs immediately
make kind-down
```

`kind` is installed into `.tools/bin` and the cluster uses `.tools/kubeconfig`, so the global kube
config is never touched.

Example request (at least 169 hourly values, oldest first; `end_time` is the hour ending of the last one):

```bash
curl -s localhost:8000/predict -H 'content-type: application/json' \
  -d '{"end_time":"2024-06-01T12:00:00Z","demand":[41000.0, 41250.5, ...]}'
```

## Results and findings (synthetic data)

**Backtest.** 730 days, 28-day holdout, all 24 horizons: MAE ≈ 850 MW (MAPE ≈ 1.9 %) vs ≈ 1,700 MW for
same-hour-last-week, a skill of about 0.50.

**Closed loop (`make demo-loop`).** A +15 % flat baseload (large new loads connecting) arrives on
2024-08-01. v1 was trained before it.
- The monitor raised drift warnings and the age rule (80 days) triggered a retrain. Live MAE rose only
  to about 1.07× the backtest: the model normalises demand by its trailing weekly level, which absorbs
  a level shift.
- The challenger (v2, 30-day recency half-life) scored MAE 1,110 vs 1,100 MW for the champion on the
  last 14 days. The gate requires a 1 % improvement, so **v1 stayed champion**. A retrain is not
  automatically an improvement, and the gate is what stops a regression from shipping.

**Why input drift does not trigger retraining by default (measured).** For one- and two-week windows
on clean data, the normalised Wasserstein distance of the monitored features against a season-matched
reference was 0.1–1.3. Under the 15 % baseload shift it was 0.1–1.4, so the ranges overlap.
Week-long weather regimes move these features as much as the drift does, and with a few hundred rows
the sampling noise alone is near Evidently's 0.1 threshold. So:
- Retraining triggers on **live accuracy** (MAE vs actuals, at least one day of forecasts) and **model age**.
- Evidently drift is still computed every run. It is saved as an HTML/JSON report, exported to
  Prometheus and raised as a **warning** alert. `--retrain-on-drift` makes it a trigger.
- The reference profile covers the whole training period and is matched to the current weeks of the
  year. Comparing December traffic with September flagged all 7 features on clean data; that was the
  first bug this found.

## Design notes

- **Registry aliases are the deployment state.** `@candidate` is the latest model that passed the gate.
  `@champion` is what serving runs; it moves only through champion/challenger or `rollback`, and every
  decision is tagged on the model version (`promotion`, `challenger_mae`, `compared_with`, `replaced_by`).
- **Fair comparison.** The challenger is trained without the last `eval_days`, and promotion refuses a
  candidate whose training data reaches into the comparison window.
- **No MLflow at serving time.** The serving image loads the raw LightGBM bundle, which includes the
  monitoring reference profile. The registry also holds a pyfunc, so `mlflow models serve`, Vertex AI or
  KServe could serve it.
- **Two images.** `runtime` is the serving image (about 0.8 GB). `pipeline` is the ops image (MLflow,
  Evidently, KFP, about 2 GB). Both images copy the same deterministically trained bundle from a shared
  builder stage.
- **MLflow store.** MLflow 3.x refuses the `./mlruns` filesystem backend by default, so local work uses a
  SQLite file. The compose stack runs an MLflow server, and on GCP Terraform describes Cloud Run + Cloud
  SQL Postgres with GCS artifacts. Phase 3 has to solve Cloud Run IAM authentication from pipeline
  components (an identity token as `MLFLOW_TRACKING_TOKEN`).
- **Prediction logs.** On kind the log goes to a ReadWriteOnce volume shared with the CronJobs, which
  only works on one node. On GKE the plan is Cloud Logging with a BigQuery sink (phase 3), which is why
  the GKE overlay leaves out the `mlops` component.
- **KFP local runner quirk.** It cannot resolve a `dsl.If` that compares a named task output with a
  pipeline parameter. The `evaluate` component therefore applies the gate itself and returns one boolean.
- **Shared machine.** LightGBM threads are capped by `GRIDCAST_JOBS`. `~/Documents` is synced to iCloud,
  which marks the editable-install `.pth` file hidden, and Python 3.12 then skips it. So tests and the
  Makefile put `src/` on `PYTHONPATH` explicitly.

## Phase 3: what deployment would still take

1. Apply the Terraform in a sandbox project, then set the repository variables `GCP_PROJECT_ID`,
   `GCP_REGION`, `GCP_WIF_PROVIDER`, `GCP_DEPLOYER_SA` and `GKE_CLUSTER`.
2. Push to GitHub. CI runs, then CD pushes images to Artifact Registry and deploys to GKE.
3. Send prediction logs to BigQuery, and run the monitor as a Cloud Run job or Vertex pipeline step that
   reads from it. Actuals come from EIA-930.
4. Authenticate pipeline components to the Cloud Run MLflow server, and run the weekly Vertex pipeline.
5. Real data: EIA-930 ERCOT hourly demand through `load_csv`, after its licence and availability have
   been checked again for this use.

## Repository layout

```
src/gridcast_platform/
  data.py features.py model.py train.py pyfunc.py cli.py   train, gate, register
  serve/app.py                                              FastAPI + Prometheus + prediction log
  monitoring/                                               reference profile, log, Evidently drift, accuracy
  retrain.py ops.py                                         policy, champion/challenger, rollback, jobs
  pipeline/training.py                                      Kubeflow pipeline (+ local run, Vertex submit)
pipelines/training_pipeline.yaml                            compiled KFP v2 spec
k8s/base, k8s/components/mlops, k8s/overlays/{kind,gke}
observability/                                              Prometheus config + alerts, Grafana dashboard
infra/terraform/                                            GCP (validate only)
.github/workflows/{ci,cd,pipeline}.yml
scripts/send_traffic.py   docker-compose.yml   tests/
```

## Credits

The feature engineering and LightGBM setup are adapted and simplified from
`electricity-demand-forecasting/src/gridcast/features/{build,calendar}.py` and `models/tabular.py`
(same author, MIT licence). The changes are described in the module docstrings.
