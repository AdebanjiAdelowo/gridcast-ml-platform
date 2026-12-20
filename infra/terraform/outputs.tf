output "image_repository" {
  description = "Push the serving image here, e.g. <url>/gridcast-serving:<git-sha>."
  value       = "${var.region}-docker.pkg.dev/${var.project_id}/${google_artifact_registry_repository.images.repository_id}"
}

output "artifacts_bucket" {
  description = "Model bundles and MLflow artifacts."
  value       = google_storage_bucket.artifacts.url
}

output "gke_cluster_name" {
  value = var.enable_gke ? google_container_cluster.autopilot[0].name : null
}

output "serving_service_account" {
  description = "Annotate the k8s ServiceAccount with this for Workload Identity."
  value       = google_service_account.serving.email
}

output "pipeline_service_account" {
  value = google_service_account.pipeline.email
}

output "vertex_endpoint_id" {
  value = var.enable_vertex_endpoint ? google_vertex_ai_endpoint.forecaster[0].id : null
}

output "github_wif_provider" {
  description = "Set as the GCP_WIF_PROVIDER repository variable for the CD workflows."
  value       = google_iam_workload_identity_pool_provider.github.name
}

output "deployer_service_account" {
  description = "Set as the GCP_DEPLOYER_SA repository variable."
  value       = google_service_account.deployer.email
}

output "mlflow_url" {
  value = var.enable_mlflow_server ? google_cloud_run_v2_service.mlflow[0].uri : null
}
