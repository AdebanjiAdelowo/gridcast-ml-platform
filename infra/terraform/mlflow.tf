# --- Optional: managed MLflow tracking server (Cloud Run + Cloud SQL Postgres + GCS artifacts) ---
resource "random_password" "mlflow_db" {
  count   = var.enable_mlflow_server ? 1 : 0
  length  = 32
  special = false
}

resource "google_sql_database_instance" "mlflow" {
  count               = var.enable_mlflow_server ? 1 : 0
  name                = "${var.name_prefix}-mlflow-${var.environment}"
  region              = var.region
  database_version    = "POSTGRES_16"
  deletion_protection = var.deletion_protection

  settings {
    tier              = var.mlflow_db_tier
    availability_type = "ZONAL"
    user_labels       = local.labels
    backup_configuration {
      enabled = true
    }
    ip_configuration {
      ipv4_enabled = true # reached only through the Cloud SQL connector on Cloud Run (no authorized networks)
    }
  }
  depends_on = [google_project_service.apis]
}

resource "google_sql_database" "mlflow" {
  count    = var.enable_mlflow_server ? 1 : 0
  name     = "mlflow"
  instance = google_sql_database_instance.mlflow[0].name
}

resource "google_sql_user" "mlflow" {
  count    = var.enable_mlflow_server ? 1 : 0
  name     = "mlflow"
  instance = google_sql_database_instance.mlflow[0].name
  password = random_password.mlflow_db[0].result
}

resource "google_secret_manager_secret" "mlflow_db_uri" {
  count     = var.enable_mlflow_server ? 1 : 0
  secret_id = "${var.name_prefix}-mlflow-db-uri"
  labels    = local.labels
  replication {
    auto {}
  }
  depends_on = [google_project_service.apis]
}

resource "google_secret_manager_secret_version" "mlflow_db_uri" {
  count  = var.enable_mlflow_server ? 1 : 0
  secret = google_secret_manager_secret.mlflow_db_uri[0].id
  secret_data = format(
    "postgresql+psycopg2://mlflow:%s@/mlflow?host=/cloudsql/%s",
    random_password.mlflow_db[0].result,
    google_sql_database_instance.mlflow[0].connection_name,
  )
}

resource "google_service_account" "mlflow" {
  count        = var.enable_mlflow_server ? 1 : 0
  account_id   = "${var.name_prefix}-mlflow"
  display_name = "GridCast MLflow tracking server"
}

resource "google_project_iam_member" "mlflow_sql" {
  count   = var.enable_mlflow_server ? 1 : 0
  project = var.project_id
  role    = "roles/cloudsql.client"
  member  = "serviceAccount:${google_service_account.mlflow[0].email}"
}

resource "google_secret_manager_secret_iam_member" "mlflow_secret" {
  count     = var.enable_mlflow_server ? 1 : 0
  secret_id = google_secret_manager_secret.mlflow_db_uri[0].id
  role      = "roles/secretmanager.secretAccessor"
  member    = "serviceAccount:${google_service_account.mlflow[0].email}"
}

resource "google_storage_bucket_iam_member" "mlflow_artifacts" {
  count  = var.enable_mlflow_server ? 1 : 0
  bucket = google_storage_bucket.artifacts.name
  role   = "roles/storage.objectAdmin"
  member = "serviceAccount:${google_service_account.mlflow[0].email}"
}

resource "google_cloud_run_v2_service" "mlflow" {
  count               = var.enable_mlflow_server ? 1 : 0
  name                = "${var.name_prefix}-mlflow"
  location            = var.region
  deletion_protection = var.deletion_protection
  ingress             = "INGRESS_TRAFFIC_ALL" # callers still need roles/run.invoker (no allUsers binding)
  labels              = local.labels

  template {
    service_account = google_service_account.mlflow[0].email
    scaling {
      min_instance_count = 0
      max_instance_count = 2
    }
    volumes {
      name = "cloudsql"
      cloud_sql_instance {
        instances = [google_sql_database_instance.mlflow[0].connection_name]
      }
    }
    containers {
      image   = var.mlflow_image
      command = ["mlflow"]
      args = [
        "server", "--host", "0.0.0.0", "--port", "8080",
        "--backend-store-uri", "$(MLFLOW_DB_URI)",
        "--artifacts-destination", "${google_storage_bucket.artifacts.url}/mlflow",
      ]
      ports {
        container_port = 8080
      }
      env {
        name = "MLFLOW_DB_URI"
        value_source {
          secret_key_ref {
            secret  = google_secret_manager_secret.mlflow_db_uri[0].secret_id
            version = "latest"
          }
        }
      }
      volume_mounts {
        name       = "cloudsql"
        mount_path = "/cloudsql"
      }
      resources {
        limits = { cpu = "1", memory = "1Gi" }
      }
    }
  }

  lifecycle {
    precondition {
      condition     = var.mlflow_image != ""
      error_message = "Set mlflow_image (the pipeline image in Artifact Registry) when enable_mlflow_server = true."
    }
  }
  depends_on = [google_secret_manager_secret_version.mlflow_db_uri, google_project_iam_member.mlflow_sql]
}

resource "google_cloud_run_v2_service_iam_member" "mlflow_invokers" {
  for_each = var.enable_mlflow_server ? toset([
    "serviceAccount:${google_service_account.pipeline.email}",
    "serviceAccount:${google_service_account.deployer.email}",
  ]) : toset([])
  name     = google_cloud_run_v2_service.mlflow[0].name
  location = var.region
  role     = "roles/run.invoker"
  member   = each.value
}
