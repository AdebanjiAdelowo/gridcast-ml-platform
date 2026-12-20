IMAGE ?= gridcast-serving:local
CLUSTER ?= gridcast
# Prefer a project-local kind binary (.tools/bin, git-ignored) over a global install.
KIND ?= $(if $(wildcard .tools/bin/kind),.tools/bin/kind,kind)
# Project-local kubeconfig: kind never touches ~/.kube/config or the global kubectl context.
export KUBECONFIG := $(CURDIR)/.tools/kubeconfig
export GRIDCAST_JOBS ?= 2
export MLFLOW_DISABLE_AGENT_HINT ?= 1
# ~/Documents is iCloud-synced here; iCloud hides .venv/*.pth, so put src on the path explicitly
export PYTHONPATH := $(CURDIR)/src$(if $(PYTHONPATH),:$(PYTHONPATH))

.PHONY: install lint test train export serve mlflow-ui image image-pipeline run-image tf-validate \
        k8s-render kind-install kind-up kind-load kind-load-pipeline kind-deploy kind-smoke kind-down \
        kind-mlops-smoke pipeline-compile pipeline-local demo-loop stack-up stack-traffic stack-monitor \
        stack-down

install:
	uv sync --all-extras
	@# macOS can flag the editable-install .pth as hidden, which Python 3.12 then skips
	-chflags nohidden .venv/lib/python3.12/site-packages/*.pth 2>/dev/null

lint:
	uv run ruff check .
	uv run ruff format --check .

test:
	uv run pytest

train:            ## train on synthetic data, log to ./mlflow.db, register, export to ./model
	uv run gridcast-platform train --export-dir model

export:           ## export the @champion from the registry into ./model
	uv run gridcast-platform export --model-uri models:/gridcast-demand-24h@champion --export-dir model

serve:
	MODEL_DIR=model uv run uvicorn --factory gridcast_platform.serve.app:create_app --port 8000

mlflow-ui:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

image:
	docker build -t $(IMAGE) .

image-pipeline:   ## ops image: MLflow, Evidently, KFP (pipeline components, CronJobs, MLflow server)
	docker build --target pipeline -t gridcast-pipeline:local .

run-image:
	docker run --rm -p 8000:8000 $(IMAGE)

tf-validate:
	cd infra/terraform && terraform fmt -check -recursive && terraform init -backend=false -input=false && terraform validate

k8s-render:
	kubectl kustomize k8s/overlays/kind

# --- local Kubernetes on kind (`make kind-install` or a kind on PATH) ---
KIND_VERSION ?= v0.33.0
kind-install:
	mkdir -p .tools/bin
	curl -fsSLo .tools/bin/kind https://github.com/kubernetes-sigs/kind/releases/download/$(KIND_VERSION)/kind-$$(uname -s | tr A-Z a-z)-$$(uname -m | sed 's/x86_64/amd64/;s/aarch64/arm64/')
	chmod +x .tools/bin/kind
	.tools/bin/kind version

kind-up:
	$(KIND) create cluster --config k8s/kind-config.yaml --kubeconfig $(KUBECONFIG)
	@# HPA needs metrics-server; kind's kubelet uses self-signed certs
	kubectl apply -f https://github.com/kubernetes-sigs/metrics-server/releases/latest/download/components.yaml
	kubectl -n kube-system patch deployment metrics-server --type=json \
	  -p='[{"op":"add","path":"/spec/template/spec/containers/0/args/-","value":"--kubelet-insecure-tls"}]'

kind-load:
	$(KIND) load docker-image $(IMAGE) --name $(CLUSTER)

kind-deploy:
	kubectl apply -k k8s/overlays/kind
	kubectl -n gridcast rollout status deployment/gridcast-serving --timeout=120s

kind-smoke:
	kubectl -n gridcast port-forward svc/gridcast-serving 8080:80 >/dev/null 2>&1 & \
	  PF=$$!; sleep 3; curl -fs localhost:8080/health; echo; kill $$PF

kind-down:
	$(KIND) delete cluster --name $(CLUSTER) --kubeconfig $(KUBECONFIG)

kind-load-pipeline:
	$(KIND) load docker-image gridcast-pipeline:local --name $(CLUSTER)

kind-mlops-smoke: ## after kind-deploy + kind-load-pipeline: send traffic, run the drift and retrain jobs now
	kubectl -n gridcast port-forward svc/gridcast-serving 8090:80 >/dev/null 2>&1 & PF=$$!; sleep 3; \
	  uv run python scripts/send_traffic.py --url http://localhost:8090 --start 2024-12-20 --hours 168 \
	  --every 2 --days 760; kill $$PF
	kubectl -n gridcast create job drift-$$(date +%s) --from=cronjob/gridcast-drift-monitor
	kubectl -n gridcast create job retrain-$$(date +%s) --from=cronjob/gridcast-retrain

# --- phase 2: Kubeflow pipeline, closed monitoring/retraining loop, observability stack ---
pipeline-compile:
	uv run gridcast-platform pipeline compile --output pipelines/training_pipeline.yaml

pipeline-local:   ## every component as a local subprocess; registers into ./mlflow.db
	uv run gridcast-platform pipeline run-local --params '{"days": 400, "n_estimators": 200}'

# Each demo run writes to a new timestamped folder under local_outputs/ (git-ignored).
DEMO ?= local_outputs/demo-$(shell date +%Y%m%d-%H%M%S)
DEMO_DATA := --days 640 --drift-start 2024-08-01 --drift-factor 0.15
GP := uv run --project $(CURDIR) gridcast-platform
demo-loop:        ## train -> serve -> drift arrives -> monitor -> retrain -> champion/challenger
	mkdir -p $(DEMO)
	cd $(DEMO) && $(GP) retrain $(DEMO_DATA) --until 2024-07-25 --n-estimators 150 --holdout-days 14 \
	  --serving-dir model
	cd $(DEMO) && $(GP) replay $(DEMO_DATA) --model-dir model --start 2024-07-25 --end 2024-09-15 --every-hours 3
	cd $(DEMO) && $(GP) monitor $(DEMO_DATA) --until 2024-09-16 --model-dir model
	cd $(DEMO) && $(GP) retrain $(DEMO_DATA) --until 2024-09-30 --n-estimators 150 --holdout-days 14 \
	  --recency-halflife-days 30 --serving-dir model
	@echo "Evidently report: $(DEMO)/reports/drift_report.html"

stack-up:         ## serving + Prometheus + Pushgateway + MLflow server (GRAFANA=1 adds Grafana on :3000)
	docker compose $(if $(GRAFANA),--profile grafana) up -d serving mlflow prometheus pushgateway \
	  $(if $(GRAFANA),grafana)

stack-traffic:
	uv run python scripts/send_traffic.py --url http://localhost:8000 --start 2025-01-05 --hours 336 \
	  --every 2 --days 760

stack-monitor:    ## drift job -> Pushgateway -> Prometheus alerts (see :9090/alerts)
	docker compose run --rm monitor

stack-down:
	docker compose down -v
