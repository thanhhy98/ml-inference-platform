# Iris Inference Platform Lab

Train and track an Iris classifier with MLflow, package it as a FastAPI service, deploy it to local Kubernetes, and observe its behavior with Prometheus and Grafana. The project follows a model from a training run to a running API.

## Architecture

```mermaid
flowchart TD
    Train["Train an Iris decision tree"] --> MLflow["Track the run and save the model in MLflow"]
    MLflow --> Image["Bundle the exported model with FastAPI"]
    Image --> Pod["Run the image in a Kubernetes Pod"]
    Client["Test client"] --> Service["Iris API Service"]
    Service --> Pod
    Prometheus["Prometheus"] -->|"Scrape metrics"| Service
    Grafana["Grafana"] -->|"Query time series"| Prometheus
```

MLflow stores experiment metadata in SQLite and saved model files in artifact storage. The Docker image bundles the exported model. The API loads it once at startup and accepts four measurements per prediction request. Kubernetes calls `/ready` to determine when the Pod can serve traffic.

## Verified results

| Check | Result |
| --- | --- |
| Model comparison | Decision trees with maximum depths of 2 and 4 both achieved **92.11% validation accuracy** (35 of 38 flowers) on the same Iris split. Depth 2 was selected for serving. |
| Prediction smoke test | The local API, Docker container, and Kubernetes Pod returned `setosa` for the sample input `[5.1, 3.5, 1.4, 0.2]`. |
| Kubernetes rollout | The Deployment rolled out successfully with one ready Pod. |
| Metrics collection | Prometheus showed the Iris API scrape target as `UP` and recorded **120 predictions** across two runs of 60 requests. Each run sent roughly one request per second. |
| HTTP status metrics | One valid and one invalid request produced separate `200` and `422` counters in Prometheus. |

These results are from a local Ubuntu laptop running Docker Desktop. The traffic runs validated telemetry collection at low load.

## Prerequisites

- Python 3.12 with `venv`
- Docker Desktop with local Kubernetes enabled
- `kubectl` configured for the `docker-desktop` context
- `curl`

Run the commands from the repository root.

## Train and export the model

```bash
python3 -m venv .venv
.venv/bin/python -m pip install mlflow==3.19.0 scikit-learn fastapi uvicorn prometheus-client
```

In `train.py`, set `max_depth = 2` and run the training script. Repeat with depth 4 to reproduce the comparison. Keep the data split and random seeds fixed between runs.

```bash
.venv/bin/python train.py
.venv/bin/mlflow server --backend-store-uri sqlite:///mlflow.db --host 127.0.0.1 --port 5000
```

Open the [MLflow UI](http://127.0.0.1:5000), find the successful `depth-2` run in `week7-iris`, and copy its **logged model ID**, which starts with `m-`. In a second terminal, export that model to a fresh `model/` directory.

```bash
read -r -p 'Depth-2 logged model ID: ' MODEL_ID
.venv/bin/python - "$MODEL_ID" <<'PY'
import sys
from shutil import copytree

import mlflow
import mlflow.artifacts

mlflow.set_tracking_uri("sqlite:///mlflow.db")
source = mlflow.artifacts.download_artifacts(artifact_uri=f"models:/{sys.argv[1]}")
copytree(source, "model")
PY
```

The export creates `model/MLmodel` and includes the trained model and its dependency file. `app.py` loads the model from `./model`.

## Deploy to local Kubernetes

Build the image in the Docker Desktop context and confirm `deployment.yaml` uses the same tag, `iris-api:week9-http`.

```bash
docker --context desktop-linux build -t iris-api:week9-http .

kubectl --context docker-desktop apply -f deployment.yaml -f service.yaml
kubectl --context docker-desktop rollout status deployment/iris-api --timeout=120s
kubectl --context docker-desktop port-forward service/iris-api 18081:80
```

Leave the port-forward running. In a second terminal, check readiness and make a prediction.

```bash
curl -fsS http://127.0.0.1:18081/ready

curl -fsS http://127.0.0.1:18081/predict \
  -H 'Content-Type: application/json' \
  -d '{"measurements":[5.1,3.5,1.4,0.2]}'
```

Expected results are `{"status":"ready"}` and `{"species":"setosa"}`. A payload with fewer than four measurements returns HTTP `422`.

## Collect and visualize metrics

```bash
kubectl --context docker-desktop apply -f prometheus.yaml
kubectl --context docker-desktop rollout status deployment/iris-prometheus --timeout=120s
kubectl --context docker-desktop port-forward deployment/iris-prometheus 19090:9090
```

Open [Prometheus Targets](http://127.0.0.1:19090/targets). The `iris-api` target should be `UP`. Prometheus scrapes `iris-api:80/metrics` inside the cluster every five seconds.

To open Grafana on a fresh cluster, run the following from another terminal.

```bash
kubectl --context docker-desktop expose deployment iris-prometheus \
  --name=iris-prometheus --port=9090 --target-port=9090
kubectl --context docker-desktop create deployment iris-grafana \
  --image=grafana/grafana:13.4.1-ubuntu
kubectl --context docker-desktop rollout status deployment/iris-grafana --timeout=180s
kubectl --context docker-desktop port-forward deployment/iris-grafana 13000:3000
```

Open [Grafana](http://127.0.0.1:13000), complete the first sign-in, and add a Prometheus data source with the URL `http://iris-prometheus:9090`. Use the same PromQL queries in Prometheus or Grafana.

| Signal | PromQL |
| --- | --- |
| Prediction requests per second | `sum(rate(iris_prediction_requests_total{job="iris-api"}[1m]))` |
| Estimated p95 model execution time in milliseconds | `1000 * histogram_quantile(0.95, sum by (le) (rate(iris_prediction_duration_seconds_bucket{job="iris-api"}[1m])))` |
| HTTP errors per second by status | `sum by (status_code) (rate(iris_prediction_requests_total{job="iris-api",status_code=~"[45].."}[1m]))` |

The latency histogram measures time inside `model.predict()`. Its smallest bucket ends at 5 ms, so estimates below that are coarse. The HTTP counter also records input validation responses such as `422`.

Generate test traffic while viewing the graphs:

```bash
for i in $(seq 1 60); do
  curl -fsS --max-time 3 http://127.0.0.1:18081/predict \
    -H 'Content-Type: application/json' \
    -d '{"measurements":[5.1,3.5,1.4,0.2]}' \
    -o /dev/null || break
  sleep 1
done
```

## Repository files

| File | Purpose |
| --- | --- |
| `train.py` | Train, evaluate, and log the decision tree in MLflow. |
| `app.py` | Load the exported model and expose predictions, readiness, and metrics. |
| `Dockerfile` | Build the serving image with the exported model. |
| `deployment.yaml` and `service.yaml` | Run the API in Kubernetes and give it a stable in-cluster address. |
| `prometheus.yaml` | Configure and run the Prometheus scraper. |

The local environment, SQLite tracking database, and exported model are generated by the setup steps and excluded from Git.
