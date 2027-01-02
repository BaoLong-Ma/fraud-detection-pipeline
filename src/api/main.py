import os
from contextlib import asynccontextmanager

import mlflow
import pandas as pd
from dotenv import load_dotenv
from fastapi import FastAPI

from src.api.contracts import PredictionOutput, TransactionInput
from src.api.database import init_db, log_prediction

load_dotenv()

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://localhost:5000")
MODEL_URI = "models:/fraud-detector-lgbm@champion"
THRESHOLD = 0.5
model = None

@asynccontextmanager
async def lifespan(app : FastAPI) : 
    global model
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    model = mlflow.lightgbm.load_model(MODEL_URI)
    init_db()
    yield

app = FastAPI(lifespan=lifespan, title="Fraud detection API")

@app.get("/health")
def health() : 
    if model is not None : 
        return {"status" : "ok", "model loaded" : True}
    return {"status" : "ok", "model loaded" : False}

@app.post("/predict", response_model=PredictionOutput)
def predict(t : TransactionInput) :
    features = t.model_dump()
    df = pd.DataFrame([features]) 

    proba_fraud = float(model.predict_proba(df)[0,1])
    is_fraud = proba_fraud >= THRESHOLD
    fraud_probability = round(proba_fraud, 3)

    log_prediction(features=features, fraud_proba=fraud_probability, is_fraud=is_fraud)

    return PredictionOutput(
        is_fraud = is_fraud,
        fraud_probability = fraud_probability,
        model_version="champion"
    )
