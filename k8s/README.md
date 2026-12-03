# RAHBAR RAGOps on Kubernetes

This directory contains all Kubernetes manifests for deploying and operating the RAHBAR RAGOps pipeline in namespace `rahbar-ragops`.

## Architecture & Responsibility Mapping
- `00-namespace.yaml`: Isolates all RAGOps workloads in `rahbar-ragops`.
- `01-pvc.yaml`: `ragops-data-pvc` (`2Gi` RWO) persists `/data/corpus`, `/data/lake` (registry, quarantine, archive, verification reports), `/data/traces` (JSONL trace logs), and `/data/eval-results`.
- `02-configmap.yaml`: Shared runtime config (`rahbar-config`) for API, candidate API, indexer, and eval jobs.
- `03-gate-configmap.yaml`: `rahbar-gate-config` holds `gate.yaml` release-gate thresholds without baking them into any image.
- `04-chroma-statefulset.yaml`: `chroma` StatefulSet (`chromadb/chroma:0.5.23`) with persistent `chroma-data` PVC.
- `05-redis.yaml`: `redis` Deployment + Service for the semantic query cache.
- `06-api-deployment.yaml` & `07-api-service.yaml`: Production `api` Deployment (`maxUnavailable: 0`, `/healthz`, `/readyz`) + Service.
- `08-api-candidate.yaml`: Candidate `api-candidate` Deployment + Service targeting its own collection (`rahbar_cand`).
- `09-ingest-job.yaml` & `10-ingest-cronjob.yaml`: The ONLY writer to Chroma (`ingest` Job + `ingest-cron` CronJob).
- `eval-job.yaml`: Runs the 3-level evaluation suite and release gate (`backoffLimit: 0`), exiting non-zero when the gate fails.

## Fresh Cluster Bring-Up

1. Build the three images (and ensure Ollama is running on the host with `nomic-embed-text` and `llama3.2:3b`):
   ```bash
   docker build -t rahbar-ragops-api:v5 -f api/Dockerfile .
   docker build -t rahbar-ragops-indexer:v1 -f indexer/Dockerfile .
   docker build -t rahbar-ragops-eval:v4 -f eval/Dockerfile .
   ```
   *(If using a multi-node `kind` cluster where Docker Desktop does not auto-share images, run `kind load docker-image rahbar-ragops-api:v5 rahbar-ragops-indexer:v1 rahbar-ragops-eval:v4`.)*

2. Apply base infrastructure, storage, config, and initial ingestion Job:
   ```bash
   kubectl apply -f k8s/00-namespace.yaml
   kubectl apply -f k8s/01-pvc.yaml
   kubectl apply -f k8s/02-configmap.yaml
   kubectl apply -f k8s/03-gate-configmap.yaml
   kubectl apply -f k8s/04-chroma-statefulset.yaml
   kubectl apply -f k8s/05-redis.yaml
   kubectl rollout status statefulset/chroma -n rahbar-ragops
   kubectl rollout status deployment/redis -n rahbar-ragops
   kubectl apply -f k8s/09-ingest-job.yaml
   kubectl wait --for=condition=complete job/ingest -n rahbar-ragops --timeout=300s
   ```

3. Deploy the production API and scheduled re-ingestion CronJob:
   ```bash
   kubectl apply -f k8s/06-api-deployment.yaml
   kubectl apply -f k8s/07-api-service.yaml
   kubectl apply -f k8s/10-ingest-cronjob.yaml
   kubectl rollout status deployment/api -n rahbar-ragops
   ```

4. Run the Part B evaluation & release gate Job:
   ```bash
   kubectl apply -f k8s/eval-job.yaml
   kubectl wait --for=condition=complete job/eval-job -n rahbar-ragops --timeout=600s
   kubectl logs job/eval-job -n rahbar-ragops
   ```

5. Controlled release (F3):
   - Index candidate collection (`rahbar_cand`), deploy `k8s/08-api-candidate.yaml`, run `eval-job` against `http://api-candidate:8000`.
   - If the gate passes, roll out to production `deployment/api` and watch with `kubectl rollout status deployment/api -n rahbar-ragops`.
   - Roll back any bad release with `kubectl rollout undo deployment/api -n rahbar-ragops`.

6. Observability (F4):
   ```bash
   kubectl logs deployment/api -n rahbar-ragops | grep rag_trace
   kubectl port-forward svc/api -n rahbar-ragops 8000:8000
   # Visit http://localhost:8000/metrics
   ```
