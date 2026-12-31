from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from fastapi import FastAPI

from src.api.contracts import PredictionOutput, TransactionInput

MODEL_URI = "models:/fraud-detector-lgbm@champion"
THRESHOLD = 0.5
model = None

@asynccontextmanager
async def lifespan(app : FastAPI) : 
    global model
    mlflow.set_tracking_uri("http://localhost:5000")
    model = mlflow.lightgbm.load_model(MODEL_URI)
    yield

app = FastAPI(lifespan=lifespan, title="Fraud detection API")

@app.get("/health")
def health() : 
    if model is not None : 
        return {"status" : "ok", "model loaded" : True}
    return {"status" : "ok", "model loaded" : False}

@app.post("/predict", response_model=PredictionOutput)
def predict(t : TransactionInput) :
    df = pd.DataFrame([t.model_dump()]) 
    proba_fraud = float(model.predict_proba(df)[0,1])
    return PredictionOutput(
        is_fraud = proba_fraud >= THRESHOLD,
        fraud_probability = round(proba_fraud, 3),
        model_version="champion"
    )
