import mlflow
import mlflow.sklearn
from fastapi import FastAPI, Response
from pydantic import BaseModel
from prometheus_client import CONTENT_TYPE_LATEST, Histogram, generate_latest

model = mlflow.sklearn.load_model("./model")
species = ("setosa", "versicolor", "virginica")
app = FastAPI()

from fastapi import Request
from prometheus_client import Counter

prediction_requests = Counter(
    "iris_prediction_requests_total",
    "Prediction HTTP requests by status code",
    ["status_code"],
)


@app.middleware("http")
async def count_prediction_requests(request: Request, call_next):
    if request.url.path != "/predict" or request.method != "POST":
        return await call_next(request)

    try:
        response = await call_next(request)
    except Exception:
        prediction_requests.labels(status_code="500").inc()
        raise

    prediction_requests.labels(status_code=str(response.status_code)).inc()
    return response

prediction_duration = Histogram(
    "iris_prediction_duration_seconds",
    "Time spent making an Iris prediction",
)


class PredictionRequest(BaseModel):
    measurements: tuple[float, float, float, float]


@app.get("/ready")
def ready():
    return {"status": "ready"}


@app.post("/predict")
def predict(request: PredictionRequest):
    with prediction_duration.time():
        prediction = model.predict([list(request.measurements)])[0]
    return {"species": species[prediction]}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)