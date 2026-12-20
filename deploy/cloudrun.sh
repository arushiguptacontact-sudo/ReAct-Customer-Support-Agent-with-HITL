#!/usr/bin/env bash
# Build the image with Cloud Build and deploy the API to Cloud Run. This creates billable resources.
#
#   PROJECT_ID=my-project REGION=us-central1 deploy/cloudrun.sh
#
# The service is public. Customers sign in with accounts from scripts/add_customer.py, and
# reviewers use the reviewer key, so nobody without one can chat or approve.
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
# SESSION_SECRET, which signs login cookies, is made here. CUSTOMER_ACCOUNTS holds the logins.
for secret in OPENROUTER_API_KEY REVIEWER_API_KEY CUSTOMER_ACCOUNTS SESSION_SECRET; do
  if ! gc secrets describe "$secret" >/dev/null 2>&1; then
    if [[ "$secret" == SESSION_SECRET ]]; then
      value="$(openssl rand -base64 48 | tr -d '\n')"
    else
      if [[ "$secret" == CUSTOMER_ACCOUNTS ]]; then
        echo "Paste the name:hash entries from scripts/add_customer.py, separated by commas."
      fi
      read -rsp "Value for ${secret}: " value && echo
      if [[ "$secret" == CUSTOMER_ACCOUNTS && "$value" != *:scrypt.* ]]; then
        echo "That is not an entry from scripts/add_customer.py." >&2
        exit 1
      fi
    fi
    [[ -n "$value" ]] || { echo "${secret} cannot be empty" >&2; exit 1; }
    printf '%s' "$value" | gc secrets create "$secret" --replication-policy automatic --data-file=-
    unset value
  fi
  gc secrets add-iam-policy-binding "$secret" \
    --member "serviceAccount:${ACCOUNT_EMAIL}" \
    --role roles/secretmanager.secretAccessor >/dev/null
done

# New projects run builds as the Compute Engine default account, which may have no roles. Build as
# an account of our own instead, allowed only to use its source and logs buckets, push to this
# repository and write logs. A build with a chosen account needs its own buckets, made here.
BUILD_ACCOUNT_EMAIL="${SERVICE}-build@${PROJECT_ID}.iam.gserviceaccount.com"
PROJECT_NUMBER="$(gc projects describe "$PROJECT_ID" --format 'value(projectNumber)')"
gc iam service-accounts describe "$BUILD_ACCOUNT_EMAIL" >/dev/null 2>&1 ||
  gc iam service-accounts create "${SERVICE}-build" --display-name "Support agent image builds"
# One bucket for the uploaded source, one for build logs: the names Cloud Build looks for.
for bucket in "gs://${PROJECT_ID}_${REGION}_cloudbuild" "gs://${PROJECT_NUMBER}-${REGION}-cloudbuild-logs"; do
  gc storage buckets describe "$bucket" >/dev/null 2>&1 ||
    gc storage buckets create "$bucket" --location "$REGION" --uniform-bucket-level-access
  for role in roles/storage.objectUser roles/storage.legacyBucketReader; do
    gc storage buckets add-iam-policy-binding "$bucket" \
      --member "serviceAccount:${BUILD_ACCOUNT_EMAIL}" --role "$role" >/dev/null
  done
done
gc artifacts repositories add-iam-policy-binding "$REPOSITORY" --location "$REGION" \
  --member "serviceAccount:${BUILD_ACCOUNT_EMAIL}" --role roles/artifactregistry.writer >/dev/null
gc projects add-iam-policy-binding "$PROJECT_ID" --condition None \
  --member "serviceAccount:${BUILD_ACCOUNT_EMAIL}" --role roles/logging.logWriter >/dev/null

# New grants can take a minute to apply. If the build fails with a permission error, run this again.
gc builds submit --tag "$IMAGE" \
  --region "$REGION" \
  --service-account "projects/${PROJECT_ID}/serviceAccounts/${BUILD_ACCOUNT_EMAIL}" \
  --default-buckets-behavior REGIONAL_USER_OWNED_BUCKET \
  .

# Exactly one instance: conversations, locks and the sample database live inside it. They are lost
# when the instance is replaced, including on every deploy. See docs/DEPLOY.md.
gc run deploy "$SERVICE" \
  --image "$IMAGE" \
  --region "$REGION" \
  --service-account "$ACCOUNT_EMAIL" \
  --min-instances 1 \
  --max-instances 1 \
  --memory 2Gi \
  --cpu 1 \
  --timeout 300 \
  --set-env-vars "TRACING_ENABLED=${TRACING_ENABLED:-false},PHOENIX_COLLECTOR_ENDPOINT=${PHOENIX_COLLECTOR_ENDPOINT:-}" \
  --set-secrets "OPENROUTER_API_KEY=OPENROUTER_API_KEY:latest,REVIEWER_API_KEY=REVIEWER_API_KEY:latest,CUSTOMER_ACCOUNTS=CUSTOMER_ACCOUNTS:latest,SESSION_SECRET=SESSION_SECRET:latest"

# Public only once the new revision is serving: a failed deploy leaves the old one running, and an
# old revision may predate logins.
gc run services add-iam-policy-binding "$SERVICE" --region "$REGION" \
  --member allUsers --role roles/run.invoker >/dev/null

URL="$(gc run services describe "$SERVICE" --region "$REGION" --format 'value(status.url)')"
echo "Deployed. Customers sign in at ${URL}/ and reviewers at ${URL}/review"
