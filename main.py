
from pathlib import Path
import json
import os
import joblib
import pandas as pd

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

BASE_DIR = Path(__file__).resolve().parent

MODEL_PATH = BASE_DIR / "model.joblib"
METADATA_PATH = BASE_DIR / "metadata.json"

app = FastAPI(
    title="Movie Box Office Revenue Predictor",
    version="1.0.0"
)

# CORS configuration

frontend_origin = os.getenv(
    "FRONTEND_ORIGIN",
    "http://localhost:8501"
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        frontend_origin,
        "http://localhost:8501",
        "http://127.0.0.1:8501"
    ],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"]
)

model = None
metadata = None


# Load model when API starts

@app.on_event("startup")
def load_artifacts():

    global model, metadata

    if MODEL_PATH.exists() and METADATA_PATH.exists():

        model = joblib.load(MODEL_PATH)

        metadata = json.loads(
            METADATA_PATH.read_text(
                encoding="utf-8"
            )
        )


# Input format

class PredictionInput(BaseModel):

    Year: int = Field(
        ...,
        ge=1900,
        le=2100
    )

    Genres: str

    Rating: float = Field(
        ...,
        ge=0,
        le=10
    )

    Vote_Count: float = Field(
        ...,
        ge=0
    )

    Original_Language: str

    Production_Countries: str


# Root route

@app.get("/")
def home():

    return {
        "message": "Movie Box Office Revenue Predictor API is running!"
    }


# Health check

@app.get("/health")
def health():

    return {
        "status": "ok",
        "model_loaded": model is not None
    }


# Send metadata to Streamlit

@app.get("/metadata")
def get_metadata():

    if metadata is None:

        raise HTTPException(
            status_code=503,
            detail="Model metadata not loaded. Run train.py first."
        )

    return metadata


# Predict movie revenue

@app.post("/predict")
def predict(payload: PredictionInput):

    if model is None:

        raise HTTPException(
            status_code=503,
            detail="Model not loaded. Run train.py first."
        )

    row = pd.DataFrame([
        payload.model_dump()
    ])

    try:

        prediction = float(
            model.predict(row)[0]
        )

    except Exception as exc:

        raise HTTPException(
            status_code=422,
            detail=f"Prediction failed: {exc}"
        )

    return {
        "predicted_worldwide_revenue": max(
            0.0,
            prediction
        ),
        "currency": "USD"
    }
