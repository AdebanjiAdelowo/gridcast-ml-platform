terraform {
  required_version = ">= 1.6"

  required_providers {
    google = {
      source  = "hashicorp/google"
      version = ">= 6.0, < 8.0"
    }
    random = {
      source  = "hashicorp/random"
      version = "~> 3.6"
    }
  }

  # Remote state for a real environment (bucket created out of band, never by this config):
  # backend "gcs" {
  #   bucket = "<tf-state-bucket>"
  #   prefix = "gridcast-ml-platform"
  # }
}

provider "google" {
  project = var.project_id
  region  = var.region
}
