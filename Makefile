IMAGE ?= gridcast-serving:local
CLUSTER ?= gridcast
# Prefer a project-local kind binary (.tools/bin, git-ignored) over a global install.
KIND ?= $(if $(wildcard .tools/bin/kind),.tools/bin/kind,kind)
# Project-local kubeconfig: kind never touches ~/.kube/config or the global kubectl context.
export KUBECONFIG := $(CURDIR)/.tools/kubeconfig
export GRIDCAST_JOBS ?= 2
export MLFLOW_DISABLE_AGENT_HINT ?= 1

.PHONY: install lint test train export serve mlflow-ui image run-image tf-validate k8s-render \
        kind-install kind-up kind-load kind-deploy kind-smoke kind-down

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

export:           ## re-export the @candidate model from the registry
	uv run gridcast-platform export --model-uri models:/gridcast-demand-24h@candidate --export-dir model

serve:
	MODEL_DIR=model uv run uvicorn --factory gridcast_platform.serve.app:create_app --port 8000

mlflow-ui:
	uv run mlflow ui --backend-store-uri sqlite:///mlflow.db --port 5000

image:
	docker build -t $(IMAGE) .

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
