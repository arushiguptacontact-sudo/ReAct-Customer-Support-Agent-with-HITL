#!/usr/bin/env bash
# Build the image with Cloud Build and deploy the API to Cloud Run. This creates billable resources.
#
#   PROJECT_ID=my-project REGION=us-central1 deploy/cloudrun.sh
#
# The service is private: callers need the Cloud Run Invoker role.
# Run it from any folder. It is safe to run again; that deploys a new revision.
set -euo pipefail

: "${PROJECT_ID:?Set PROJECT_ID to your Google Cloud project}"
REGION="${REGION:-us-central1}"
SERVICE="${SERVICE:-support-agent}"
REPOSITORY="${REPOSITORY:-support-agent}"
IMAGE="${REGION}-docker.pkg.dev/${PROJECT_ID}/${REPOSITORY}/${SERVICE}:$(date +%Y%m%d-%H%M%S)"
ACCOUNT="${SERVICE}-run"
ACCOUNT_EMAIL="${ACCOUNT}@${PROJECT_ID}.iam.gserviceaccount.com"

cd "$(dirname "$0")/.."
gc() { gcloud --project "$PROJECT_ID" --quiet "$@"; }

echo "Deploying ${SERVICE} to ${PROJECT_ID} (${REGION})"
gc services enable run.googleapis.com cloudbuild.googleapis.com \
  artifactregistry.googleapis.com secretmanager.googleapis.com

gc artifacts repositories describe "$REPOSITORY" --location "$REGION" >/dev/null 2>&1 ||
  gc artifacts repositories create "$REPOSITORY" --location "$REGION" --repository-format docker

gc iam service-accounts describe "$ACCOUNT_EMAIL" >/dev/null 2>&1 ||
  gc iam service-accounts create "$ACCOUNT" --display-name "Support agent on Cloud Run"

# Keys live in Secret Manager. They are typed in once, never passed as arguments or stored in the image.
for secret in OPENROUTER_API_KEY REVIEWER_API_KEY; do
  if ! gc secrets describe "$secret" >/dev/null 2>&1; then
    read -rsp "Value for ${secret}: " value && echo
    [[ -n "$value" ]] || { echo "${secret} cannot be empty" >&2; exit 1; }
    printf '%s' "$value" | gc secrets create "$secret" --replication-policy automatic --data-file=-
    unset value
  fi
  gc secrets add-iam-policy-binding "$secret" \
    --member "serviceAccount:${ACCOUNT_EMAIL}" \
    --role roles/secretmanager.secretAccessor >/dev/null
done

gc builds submit --tag "$IMAGE" .

# Exactly one instance: conversations, locks and the sample database live inside it. They are lost
# when the instance is replaced, including on every deploy. See docs/DEPLOY.md.
gc run deploy "$SERVICE" \
  --image "$IMAGE" \
  --region "$REGION" \
  --service-account "$ACCOUNT_EMAIL" \
  --no-allow-unauthenticated \
  --min-instances 1 \
  --max-instances 1 \
  --memory 2Gi \
  --cpu 1 \
  --timeout 300 \
  --set-env-vars "TRACING_ENABLED=${TRACING_ENABLED:-false},PHOENIX_COLLECTOR_ENDPOINT=${PHOENIX_COLLECTOR_ENDPOINT:-}" \
  --set-secrets "OPENROUTER_API_KEY=OPENROUTER_API_KEY:latest,REVIEWER_API_KEY=REVIEWER_API_KEY:latest"

echo "Deployed. Reach it from this machine with:"
echo "  gcloud run services proxy ${SERVICE} --project ${PROJECT_ID} --region ${REGION}"
