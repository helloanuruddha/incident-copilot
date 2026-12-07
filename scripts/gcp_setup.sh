#!/usr/bin/env bash
# One-time GCP setup for incident-copilot. Safe to re-run (existing resources are skipped).
#
# Creates: required APIs, Artifact Registry repo, runtime + deployer service accounts,
# Workload Identity Federation (GitHub OIDC -> deployer SA), and a budget alert.
#
# Usage: PROJECT_ID=... [REGION=asia-south1] [GITHUB_REPO=owner/name] [BUDGET=50] scripts/gcp_setup.sh
set -euo pipefail

PROJECT_ID="${PROJECT_ID:?set PROJECT_ID}"
REGION="${REGION:-asia-south1}"
GITHUB_REPO="${GITHUB_REPO:-helloanuruddha/incident-copilot}"
BUDGET="${BUDGET:-50}"

AR_REPO="incident-copilot"
RUNTIME_SA="incident-copilot-run"
DEPLOYER_SA="github-deployer"
POOL="github"
PROVIDER="github-oidc"

gc() { gcloud --project "$PROJECT_ID" --quiet "$@"; }
exists() { "$@" >/dev/null 2>&1; }

PROJECT_NUMBER="$(gcloud projects describe "$PROJECT_ID" --format='value(projectNumber)')"
RUNTIME_EMAIL="${RUNTIME_SA}@${PROJECT_ID}.iam.gserviceaccount.com"
DEPLOYER_EMAIL="${DEPLOYER_SA}@${PROJECT_ID}.iam.gserviceaccount.com"

echo "==> Enabling APIs"
gc services enable run.googleapis.com artifactregistry.googleapis.com iam.googleapis.com \
  iamcredentials.googleapis.com sts.googleapis.com cloudresourcemanager.googleapis.com \
  billingbudgets.googleapis.com cloudbilling.googleapis.com

echo "==> Artifact Registry repo"
exists gc artifacts repositories describe "$AR_REPO" --location "$REGION" ||
  gc artifacts repositories create "$AR_REPO" --repository-format docker --location "$REGION" \
    --description "incident-copilot images"

echo "==> Service accounts"
exists gc iam service-accounts describe "$RUNTIME_EMAIL" ||
  gc iam service-accounts create "$RUNTIME_SA" --display-name "incident-copilot Cloud Run runtime"
exists gc iam service-accounts describe "$DEPLOYER_EMAIL" ||
  gc iam service-accounts create "$DEPLOYER_SA" --display-name "GitHub Actions deployer"

echo "==> IAM roles"
gc projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:${RUNTIME_EMAIL}" \
  --role roles/logging.logWriter --condition None >/dev/null
for role in roles/run.admin roles/artifactregistry.writer; do
  gc projects add-iam-policy-binding "$PROJECT_ID" --member "serviceAccount:${DEPLOYER_EMAIL}" \
    --role "$role" --condition None >/dev/null
done
# Deployer may deploy Cloud Run services that run as the runtime SA (and only that SA).
gc iam service-accounts add-iam-policy-binding "$RUNTIME_EMAIL" \
  --member "serviceAccount:${DEPLOYER_EMAIL}" --role roles/iam.serviceAccountUser >/dev/null

echo "==> Workload Identity Federation"
exists gc iam workload-identity-pools describe "$POOL" --location global ||
  gc iam workload-identity-pools create "$POOL" --location global --display-name "GitHub Actions"
exists gc iam workload-identity-pools providers describe "$PROVIDER" --location global \
  --workload-identity-pool "$POOL" ||
  gc iam workload-identity-pools providers create-oidc "$PROVIDER" --location global \
    --workload-identity-pool "$POOL" --display-name "GitHub OIDC" \
    --issuer-uri "https://token.actions.githubusercontent.com" \
    --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
    --attribute-condition "assertion.repository == '${GITHUB_REPO}'"
gc iam service-accounts add-iam-policy-binding "$DEPLOYER_EMAIL" \
  --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/attribute.repository/${GITHUB_REPO}" \
  >/dev/null

echo "==> Budget alert (${BUDGET} USD)"
BILLING_ACCOUNT="$(gcloud billing projects describe "$PROJECT_ID" --format='value(billingAccountName)' | sed 's|billingAccounts/||')"
if [[ -z "$BILLING_ACCOUNT" ]]; then
  echo "    No billing account linked; skipping budget."
elif gcloud billing budgets list --billing-account "$BILLING_ACCOUNT" --format='value(displayName)' 2>/dev/null |
  grep -qx "incident-copilot"; then
  echo "    Budget already exists."
else
  gcloud billing budgets create --billing-account "$BILLING_ACCOUNT" --display-name "incident-copilot" \
    --budget-amount "${BUDGET}USD" --filter-projects "projects/${PROJECT_ID}" \
    --threshold-rule percent=0.5 --threshold-rule percent=0.9 --threshold-rule percent=1.0 ||
    echo "    Could not create budget (needs Billing Account Administrator); create it in the console."
fi

echo
echo "Done. Set these GitHub Actions variables (Settings > Secrets and variables > Actions > Variables):"
echo "  GCP_PROJECT_ID=${PROJECT_ID}"
echo "  GCP_REGION=${REGION}"
echo "  GCP_WIF_PROVIDER=projects/${PROJECT_NUMBER}/locations/global/workloadIdentityPools/${POOL}/providers/${PROVIDER}"
echo "  GCP_DEPLOYER_SA=${DEPLOYER_EMAIL}"
echo "  GCP_RUNTIME_SA=${RUNTIME_EMAIL}"
