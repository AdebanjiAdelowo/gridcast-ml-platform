variable "project_id" {
  description = "GCP project to deploy into."
  type        = string
}

variable "region" {
  description = "Region for the registry, bucket, cluster and Vertex AI resources."
  type        = string
  default     = "europe-west1"
}

variable "name_prefix" {
  description = "Prefix for every resource name."
  type        = string
  default     = "gridcast"

  validation {
    condition     = can(regex("^[a-z][a-z0-9-]{2,20}$", var.name_prefix))
    error_message = "name_prefix must be 3-21 lowercase letters, digits or hyphens, starting with a letter."
  }
}

variable "environment" {
  description = "Environment label, e.g. dev or prod."
  type        = string
  default     = "dev"
}

variable "enable_gke" {
  description = "Create the GKE Autopilot cluster that runs the k8s/ manifests."
  type        = bool
  default     = true
}

variable "enable_vertex_endpoint" {
  description = "Create a Vertex AI endpoint (managed alternative to GKE serving). Deploying a model to it is a phase 2 pipeline step."
  type        = bool
  default     = false
}

variable "deletion_protection" {
  description = "Protect the cluster and bucket from terraform destroy. Keep true outside throwaway sandboxes."
  type        = bool
  default     = true
}

variable "model_artifact_retention_days" {
  description = "Days after which noncurrent versions of model artifacts are deleted."
  type        = number
  default     = 90
}

variable "vertex_endpoint_id" {
  description = "Numeric ID for the Vertex AI endpoint (Vertex requires digits only, max 10, no leading zero)."
  type        = string
  default     = "2400240024"

  validation {
    condition     = can(regex("^[1-9][0-9]{0,9}$", var.vertex_endpoint_id))
    error_message = "vertex_endpoint_id must be 1-10 digits without a leading zero."
  }
}

variable "github_repository" {
  description = "owner/name of the GitHub repo allowed to deploy through Workload Identity Federation."
  type        = string
  default     = "AdebanjiAdelowo/gridcast-ml-platform"
}

variable "enable_mlflow_server" {
  description = "Run the MLflow tracking server on Cloud Run with a Cloud SQL Postgres backend."
  type        = bool
  default     = false
}

variable "mlflow_image" {
  description = "Image for the MLflow server: the pipeline image pushed to Artifact Registry."
  type        = string
  default     = ""
}

variable "mlflow_db_tier" {
  description = "Cloud SQL machine tier for the MLflow backend store."
  type        = string
  default     = "db-f1-micro"
}
