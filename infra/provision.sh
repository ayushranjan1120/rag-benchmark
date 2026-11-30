#!/usr/bin/env bash
# Provision Azure resources for the RAG benchmark. Idempotent. NO secrets: all data-plane access is Entra RBAC.
# Usage: infra/provision.sh [location]   (needs `az login`; the caller needs Owner/User Access Administrator on the RG)
set -euo pipefail
LOC="${1:-centralindia}"
SUF="$(az account show --query id -o tsv | cut -c1-6)"
RG="${RG:-rg-ragbench-eus}"; ST="stragbench${SUF}"; COSMOS="cosmos-ragbench-${SUF}"; REDIS="redis-ragbench-${SUF}"
ACR="acrragbench${SUF}"; LAW="law-ragbench"; AI="appi-ragbench"; ID="id-ragbench"; ENV="cae-ragbench"; APP="ca-ragbench"
ME="$(az ad signed-in-user show --query id -o tsv)"
SUB="$(az account show --query id -o tsv)"

for p in Microsoft.App Microsoft.Cache Microsoft.OperationalInsights Microsoft.ContainerRegistry Microsoft.DocumentDB Microsoft.Storage; do
  az provider register --namespace "$p" --wait >/dev/null; done

az group create -n "$RG" -l "$LOC" -o none
az identity create -g "$RG" -n "$ID" -o none
PID="$(az identity show -g "$RG" -n "$ID" --query principalId -o tsv)"; CID="$(az identity show -g "$RG" -n "$ID" --query id -o tsv)"

# Storage (shared-key disabled => Entra only)
az storage account create -g "$RG" -n "$ST" -l "$LOC" --sku Standard_LRS --allow-shared-key-access false --min-tls-version TLS1_2 --allow-blob-public-access false -o none
SID="$(az storage account show -g "$RG" -n "$ST" --query id -o tsv)"
for who in "$ME" "$PID"; do az role assignment create --assignee-object-id "$who" --assignee-principal-type $([ "$who" = "$ME" ] && echo User || echo ServicePrincipal) --role "Storage Blob Data Contributor" --scope "$SID" -o none || true; done
for c in raw-docs parsed-chunks graph-snapshots; do az storage container create --account-name "$ST" -n "$c" --auth-mode login -o none; done

# Cosmos DB NoSQL: autoscale, DiskANN vector policy, partition key /tenant_id, local (key) auth disabled
az cosmosdb create -g "$RG" -n "$COSMOS" --locations regionName="$LOC" --capabilities EnableNoSQLVectorSearch --disable-key-based-metadata-write-access true -o none
az cosmosdb update -g "$RG" -n "$COSMOS" --disable-local-auth true -o none 2>/dev/null || true
az cosmosdb sql database create -g "$RG" -a "$COSMOS" -n ragbench -o none
VEC='{"vectorEmbeddings":[{"path":"/embedding","dataType":"float32","distanceFunction":"cosine","dimensions":768}]}'
IDX='{"indexingMode":"consistent","includedPaths":[{"path":"/*"}],"excludedPaths":[{"path":"/embedding/*"},{"path":"/\"_etag\"/?"}],"vectorIndexes":[{"path":"/embedding","type":"diskANN"}]}'
for c in chunks entities communities; do
  az cosmosdb sql container create -g "$RG" -a "$COSMOS" -d ragbench -n "$c" -p /tenant_id --max-throughput 1000 --vector-embeddings "$VEC" --idx "$IDX" -o none; done
for c in edges traces; do az cosmosdb sql container create -g "$RG" -a "$COSMOS" -d ragbench -n "$c" -p /tenant_id --max-throughput 1000 -o none; done
CID_COSMOS="$(az cosmosdb show -g "$RG" -n "$COSMOS" --query id -o tsv)"
for who in "$ME" "$PID"; do az cosmosdb sql role assignment create -g "$RG" -a "$COSMOS" --role-definition-id 00000000-0000-0000-0000-000000000002 --principal-id "$who" --scope "$CID_COSMOS" -o none || true; done

# Redis (Entra auth, access keys disabled)
az redis create -g "$RG" -n "$REDIS" -l "$LOC" --sku Basic --vm-size c0 --disable-access-keys true --redis-configuration "{\"aad-enabled\":\"true\"}" --minimum-tls-version 1.2 -o none
for who in "$ME" "$PID"; do az redis access-policy-assignment create -g "$RG" -n "$REDIS" --policy-name "own$(echo $who | tr -d - | cut -c1-8)" --object-id "$who" --object-id-alias "a$(echo $who | tr -d - | cut -c1-8)" --access-policy-name "Data Owner" -o none 2>/dev/null || true; done

# Observability
az monitor log-analytics workspace create -g "$RG" -n "$LAW" -l "$LOC" -o none
az monitor app-insights component create -g "$RG" -a "$AI" -l "$LOC" --workspace "$LAW" -o none
AICS="$(az monitor app-insights component show -g "$RG" -a "$AI" --query connectionString -o tsv)"

# ACR + ACA
az acr create -g "$RG" -n "$ACR" --sku Basic --admin-enabled false -o none
az role assignment create --assignee-object-id "$PID" --assignee-principal-type ServicePrincipal --role AcrPull --scope "$(az acr show -n "$ACR" --query id -o tsv)" -o none || true
az acr build -r "$ACR" -t ragbench:latest . 
az containerapp env create -g "$RG" -n "$ENV" -l "$LOC" --logs-workspace-id "$(az monitor log-analytics workspace show -g "$RG" -n "$LAW" --query customerId -o tsv)" --logs-workspace-key "$(az monitor log-analytics workspace get-shared-keys -g "$RG" -n "$LAW" --query primarySharedKey -o tsv)" -o none
# OPENROUTER_API_KEY is injected from the caller's environment into an ACA secret (never written to disk or git).
az containerapp create -g "$RG" -n "$APP" --environment "$ENV" --image "$ACR.azurecr.io/ragbench:latest" \
  --registry-server "$ACR.azurecr.io" --registry-identity "$CID" --user-assigned "$CID" \
  --target-port 8000 --ingress external --cpu 1.5 --memory 3Gi --min-replicas 2 --max-replicas 50 \
  --scale-rule-name http-100 --scale-rule-type http --scale-rule-http-concurrency 100 \
  --secrets "orkey=${OPENROUTER_API_KEY:?set OPENROUTER_API_KEY}" \
  --env-vars OPENROUTER_API_KEY=secretref:orkey STORE_BACKEND=azure AZURE_STORAGE_ACCOUNT_URL="https://$ST.blob.core.windows.net" \
  COSMOS_ENDPOINT="https://$COSMOS.documents.azure.com:443/" REDIS_HOST="$REDIS.redis.cache.windows.net" \
  APPLICATIONINSIGHTS_CONNECTION_STRING="$AICS" AZURE_CLIENT_ID="$(az identity show -g "$RG" -n "$ID" --query clientId -o tsv)" -o none
echo "App URL: https://$(az containerapp show -g "$RG" -n "$APP" --query properties.configuration.ingress.fqdn -o tsv)"
cat > infra/resources.env <<ENVEOF
AZURE_STORAGE_ACCOUNT_URL=https://$ST.blob.core.windows.net
COSMOS_ENDPOINT=https://$COSMOS.documents.azure.com:443/
REDIS_HOST=$REDIS.redis.cache.windows.net
ENVEOF
