import pickle
import pandas as pd
import numpy as np
from fastapi import FastAPI
from pydantic import BaseModel
import logging
from logging.handlers import RotatingFileHandler
import time
import os

import logging

logger = logging.getLogger("housing_api")
logger.setLevel(logging.INFO)

formatter = logging.Formatter(
    "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)

console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)

# Evita logs duplicados
if not logger.handlers:
    logger.addHandler(console_handler)

logger.info("Inicializando API de previsão de imóveis")


MODEL_DIR = "model"

def load_current_model():
    pointer_path = os.path.join(MODEL_DIR, "current_model.txt")

    with open(pointer_path, "r") as f:
        model_filename = f.read().strip()

    model_path = os.path.join(MODEL_DIR, model_filename)

    with open(model_path, "rb") as f:
        model = pickle.load(f)

    return model

def load_current_features():
    pointer_path = os.path.join(MODEL_DIR, "current_model.txt")

    with open(pointer_path, "r") as f:
        model_filename = f.read().strip()

    features_filename = model_filename.replace(".pkl", "_features.pkl")
    features_path = os.path.join(MODEL_DIR, features_filename)

    with open(features_path, "rb") as f:
        features = pickle.load(f)

    return features


model = load_current_model()
model_features = load_current_features()

logger.info("Modelo e features carregados com sucesso")

# =========================
# FastAPI
# =========================
app = FastAPI(
    title="California Housing Price Predictor",
    description="API para previsão de preços de imóveis usando XGBoost",
    version="1.0"
)

# =========================
# Schema de entrada
# =========================
class HouseInput(BaseModel):
    longitude: float
    latitude: float
    housing_median_age: float
    total_rooms: float
    total_bedrooms: float
    population: float
    households: float
    median_income: float
    ocean_proximity: str  # INLAND, NEAR OCEAN, etc.

@app.get("/health")
def health():
    return {"status": "ok"}

# =========================
# Endpoint
# =========================
@app.post("/predict")
def predict_price(data: HouseInput):

    logger.info(f"Requisição recebida: {data.dict()}")

    start_time = time.time()

    try:
        # Criar DataFrame
        df = pd.DataFrame([data.dict()])

        # =========================
        # Feature Engineering
        # =========================
        df["total_bedrooms"] = df["total_bedrooms"].fillna(
            df["total_bedrooms"].mean()
        )

        df["rooms_per_household"] = df["total_rooms"] / df["households"]
        df["bedrooms_per_room"] = df["total_bedrooms"] / df["total_rooms"]
        df["population_per_household"] = df["population"] / df["households"]
        df["rooms_per_person"] = df["total_rooms"] / df["population"]
        df["lat_long"] = df["latitude"] * df["longitude"]

        logger.debug("Feature engineering aplicado")

        # =========================
        # One-Hot Encoding
        # =========================
        df = pd.get_dummies(df, columns=["ocean_proximity"], drop_first=True)

        # =========================
        # Garantir mesmas colunas do treino
        # =========================
        for col in model_features:
            if col not in df.columns:
                df[col] = 0

        df = df[model_features]

        # =========================
        # Previsão
        # =========================
        prediction = float(model.predict(df)[0])

        elapsed = time.time() - start_time

        logger.info(
            f"Previsão realizada com sucesso | "
            f"valor={prediction:.2f} | tempo={elapsed:.4f}s"
        )

        return {
            "predicted_price_usd": prediction
        }

    except Exception as e:
        logger.error(
            "Erro ao processar requisição de previsão",
            exc_info=True
        )
        return {
            "error": "Erro interno ao processar a previsão"
        }

# Executar com:
# uvicorn main:app --reload

"""
{
  "longitude": -122.23,
  "latitude": 37.88,
  "housing_median_age": 41.0,
  "total_rooms": 880.0,
  "total_bedrooms": 129.0,
  "population": 322.0,
  "households": 126.0,
  "median_income": 8.3252,
  "ocean_proximity": "NEAR BAY"
}

"""