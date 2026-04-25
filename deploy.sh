#!/usr/bin/env bash
# Quick deploy script — sets up all required GCP resources and deploys to Cloud Run.
# Usage: bash deploy.sh
set -euo pipefail

PROJECT_ID="hack2skill-promptwar-warmup"
REGION="us-central1"
SERVICE_NAME="learning-companion"
SA_NAME="learning-companion-sa"
REPO_NAME="learning-companion"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/app"

echo "==> Setting project"
gcloud config set project "${PROJECT_ID}"

echo "==> Enabling required APIs"
gcloud services enable \
  run.googleapis.com \
  aiplatform.googleapis.com \
  firestore.googleapis.com \
  secretmanager.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  logging.googleapis.com \
  monitoring.googleapis.com \
  --quiet

echo "==> Creating Artifact Registry repository (if not exists)"
gcloud artifacts repositories create "${REPO_NAME}" \
  --repository-format=docker \
  --location="${REGION}" \
  --quiet 2>/dev/null || true

echo "==> Creating service account (if not exists)"
gcloud iam service-accounts create "${SA_NAME}" \
  --display-name="Learning Companion Service Account" \
  --quiet 2>/dev/null || true

SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

echo "==> Granting IAM roles to service account"
for ROLE in \
  roles/aiplatform.user \
  roles/datastore.user \
  roles/secretmanager.secretAccessor \
  roles/logging.logWriter \
  roles/monitoring.metricWriter; do
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="${ROLE}" \
    --quiet
done

echo "==> Creating Firestore database (if not exists)"
gcloud firestore databases create \
  --location="${REGION}" \
  --quiet 2>/dev/null || true

echo "==> Building Docker image"
gcloud builds submit \
  --tag "${IMAGE}:latest" \
  --project "${PROJECT_ID}" \
  --quiet

echo "==> Deploying to Cloud Run"
gcloud run deploy "${SERVICE_NAME}" \
  --image="${IMAGE}:latest" \
  --region="${REGION}" \
  --platform=managed \
  --allow-unauthenticated \
  --min-instances=0 \
  --max-instances=5 \
  --memory=512Mi \
  --cpu=1 \
  --service-account="${SA_EMAIL}" \
  --set-env-vars="GOOGLE_CLOUD_PROJECT=${PROJECT_ID},VERTEX_LOCATION=${REGION},ENVIRONMENT=production" \
  --quiet

echo "==> Deployed!"
gcloud run services describe "${SERVICE_NAME}" \
  --region="${REGION}" \
  --format="value(status.url)"
