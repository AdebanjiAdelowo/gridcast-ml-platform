locals {
  labels = {
    app         = "gridcast-ml-platform"
    environment = var.environment
    managed_by  = "terraform"
  }
  serving_ksa = "gridcast/gridcast-serving" # namespace/name of the Kubernetes ServiceAccount in k8s/base
}

resource "google_project_service" "apis" {
  for_each = toset([
    "artifactregistry.googleapis.com",
    "container.googleapis.com",
    "storage.googleapis.com",
    "aiplatform.googleapis.com",
    "iam.googleapis.com",
    "iamcredentials.googleapis.com",
    "sts.googleapis.com",
    "run.googleapis.com",
    "sqladmin.googleapis.com",
    "secretmanager.googleapis.com",
  ])
  service            = each.value
  disable_on_destroy = false
}

# --- Container images -------------------------------------------------------
resource "google_artifact_registry_repository" "images" {
  location      = var.region
  repository_id = "${var.name_prefix}-images"
  description   = "Serving and pipeline images for GridCast"
  format        = "DOCKER"
  labels        = local.labels

  cleanup_policies {
    id     = "keep-recent"
    action = "KEEP"
    most_recent_versions {
      keep_count = 20
    }
  }

  depends_on = [google_project_service.apis]
}

# --- Model artifacts and MLflow artifact store -------------------------------
resource "google_storage_bucket" "artifacts" {
  name                        = "${var.project_id}-${var.name_prefix}-artifacts"
  location                    = var.region
  uniform_bucket_level_access = true
  public_access_prevention    = "enforced"
  force_destroy               = !var.deletion_protection
  labels                      = local.labels

  versioning {
    enabled = true
  }

  lifecycle_rule {
    condition {
      days_since_noncurrent_time = var.model_artifact_retention_days
    }
    action {
      type = "Delete"
    }
  }

  depends_on = [google_project_service.apis]
}

# --- Identities ---------------------------------------------------------------
resource "google_service_account" "serving" {
  account_id   = "${var.name_prefix}-serving"
  display_name = "GridCast model serving"
}

resource "google_service_account" "pipeline" {
  account_id   = "${var.name_prefix}-pipeline"
  display_name = "GridCast training pipeline (phase 2: Vertex AI Pipelines)"
}

resource "google_storage_bucket_iam_member" "serving_read" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectViewer"
  member = "serviceAccount:${google_service_account.serving.email}"
}

resource "google_storage_bucket_iam_member" "pipeline_write" {
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.pipeline.email}"
}

resource "google_artifact_registry_repository_iam_member" "serving_pull" {
  location   = google_artifact_registry_repository.images.location
  repository = google_artifact_registry_repository.images.name
  role       = "roles/artifactregistry.reader"
  member     = "serviceAccount:${google_service_account.serving.email}"
}

resource "google_project_iam_member" "pipeline_vertex" {
  project = var.project_id
  role    = "roles/aiplatform.user"
  member  = "serviceAccount:${google_service_account.pipeline.email}"
}

# --- Serving option A: GKE Autopilot -----------------------------------------
resource "google_container_cluster" "autopilot" {
  count = var.enable_gke ? 1 : 0

  name                = "${var.name_prefix}-${var.environment}"
  location            = var.region
  enable_autopilot    = true
  deletion_protection = var.deletion_protection
  resource_labels     = local.labels

  release_channel {
    channel = "REGULAR"
  }

  workload_identity_config {
    workload_pool = "${var.project_id}.svc.id.goog"
  }

  depends_on = [google_project_service.apis]
}

# Lets the Kubernetes ServiceAccount in k8s/base act as the serving Google service account.
resource "google_service_account_iam_member" "serving_workload_identity" {
  count = var.enable_gke ? 1 : 0

  service_account_id = google_service_account.serving.name
  role               = "roles/iam.workloadIdentityUser"
  member             = "serviceAccount:${var.project_id}.svc.id.goog[${local.serving_ksa}]"

  depends_on = [google_container_cluster.autopilot]
}

# --- Serving option B: Vertex AI endpoint ------------------------------------
resource "google_vertex_ai_endpoint" "forecaster" {
  count = var.enable_vertex_endpoint ? 1 : 0

  name         = var.vertex_endpoint_id # Vertex requires a numeric endpoint ID
  display_name = "GridCast 24h demand forecaster"
  location     = var.region
  region       = var.region
  labels       = local.labels

  depends_on = [google_project_service.apis]
}
