#!/usr/bin/env bash
# Run by a subscription/RG OWNER (or User Access Administrator). Grants the data-plane roles the benchmark needs.
set -euo pipefail
RG="${RG:-rg-ragbench-eus}"; SUF="cab769"
DEV=481d41de-363e-4156-90aa-69236cecca0b   # developer (ebai_...@nuveproeaazure.onmicrosoft.com)
APP=8a44bc4f-3fdc-4ae5-b31e-2b6c23323692   # managed identity id-ragbench
ST=$(az storage account show -g $RG -n stragbench$SUF --query id -o tsv)
for p in "$DEV:User" "$APP:ServicePrincipal"; do
  az role assignment create --assignee-object-id "${p%%:*}" --assignee-principal-type "${p##*:}" --role "Storage Blob Data Contributor" --scope "$ST" -o none
done
ACR=$(az acr show -g $RG -n acrragbench$SUF --query id -o tsv 2>/dev/null || true)
[ -n "$ACR" ] && az role assignment create --assignee-object-id $APP --assignee-principal-type ServicePrincipal --role AcrPull --scope "$ACR" -o none
echo "roles granted"
