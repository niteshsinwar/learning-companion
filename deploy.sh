#!/usr/bin/env bash
# Full deployment script — sets up GCP resources and deploys to Cloud Run.
# Usage: bash deploy.sh
set -euo pipefail

PROJECT_ID="hack2skill-promptwar-warmup"
REGION="us-central1"
SERVICE_NAME="learning-companion"
SA_NAME="learning-companion-sa"
REPO_NAME="learning-companion"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPO_NAME}/app"
GEMINI_API_KEY="${GEMINI_API_KEY:-AIzaSyCwlFFyqKtAU128SwcTZaXC84pQaJsQ6VA}"

echo "==> [1/8] Setting project"
gcloud config set project "${PROJECT_ID}"

echo "==> [2/8] Enabling required APIs"
gcloud services enable \
  run.googleapis.com \
  aiplatform.googleapis.com \
  firestore.googleapis.com \
  secretmanager.googleapis.com \
  cloudbuild.googleapis.com \
  artifactregistry.googleapis.com \
  logging.googleapis.com \
  monitoring.googleapis.com \
  pubsub.googleapis.com \
  --quiet

echo "==> [3/8] Creating Artifact Registry repository (if not exists)"
gcloud artifacts repositories create "${REPO_NAME}" \
  --repository-format=docker \
  --location="${REGION}" \
  --quiet 2>/dev/null || echo "  (already exists)"

echo "==> [4/8] Creating service account"
gcloud iam service-accounts create "${SA_NAME}" \
  --display-name="Learning Companion Service Account" \
  --quiet 2>/dev/null || echo "  (already exists)"

SA_EMAIL="${SA_NAME}@${PROJECT_ID}.iam.gserviceaccount.com"

echo "==> [5/8] Granting IAM roles"
for ROLE in \
  roles/aiplatform.user \
  roles/datastore.user \
  roles/secretmanager.secretAccessor \
  roles/logging.logWriter \
  roles/monitoring.metricWriter \
  roles/pubsub.publisher; do
  gcloud projects add-iam-policy-binding "${PROJECT_ID}" \
    --member="serviceAccount:${SA_EMAIL}" \
    --role="${ROLE}" \
    --quiet 2>/dev/null || true
done

echo "==> [6/8] Storing Gemini API key in Secret Manager"
echo -n "${GEMINI_API_KEY}" | \
  gcloud secrets create gemini-api-key --data-file=- --quiet 2>/dev/null || \
  echo -n "${GEMINI_API_KEY}" | \
  gcloud secrets versions add gemini-api-key --data-file=- --quiet

echo "==> [7/8] Building and pushing Docker image via Cloud Build"
gcloud builds submit \
  --tag "${IMAGE}:latest" \
  --project "${PROJECT_ID}" \
  --quiet

echo "==> [8/8] Deploying to Cloud Run"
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
  --set-env-vars="GOOGLE_CLOUD_PROJECT=${PROJECT_ID},VERTEX_LOCATION=${REGION},ENVIRONMENT=production,USE_GEMINI_API_KEY=true,GEMINI_MODEL=gemini-2.5-flash,ALLOWED_ORIGINS=*" \
  --set-secrets="GEMINI_API_KEY=gemini-api-key:latest" \
  --quiet

echo ""
echo "==> DEPLOYED SUCCESSFULLY!"
SERVICE_URL=$(gcloud run services describe "${SERVICE_NAME}" \
  --region="${REGION}" \
  --format="value(status.url)")
echo "==> URL: ${SERVICE_URL}"
