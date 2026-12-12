
import json
import joblib
import pandas as pd

from pathlib import Path
from fastapi import FastAPI, HTTPException
from typing import Any

# Project directory
ROOT = Path(__file__).resolve().parents[1]

MODEL_PATH = ROOT / "models" / "best_model.pkl"
FEATURE_PATH = ROOT / "data" / "processed" / "pipeline" / "feature_names.json"

# Load trained model
model = joblib.load(MODEL_PATH)

# Load training feature names
with open(FEATURE_PATH, "r") as f:
    feature_names = json.load(f)

# Initialize FastAPI
app = FastAPI(
    title="Customer Churn Prediction API",
    description="ML API for predicting customer churn using XGBoost",
    version="1.0.0"
)

# Original input columns used during training
REQUIRED_FIELDS = [
    "gender",
    "SeniorCitizen",
    "Partner",
    "Dependents",
    "tenure",
    "PhoneService",
    "MultipleLines",
    "InternetService",
    "OnlineSecurity",
    "OnlineBackup",
    "DeviceProtection",
    "TechSupport",
    "StreamingTV",
    "StreamingMovies",
    "Contract",
    "PaperlessBilling",
    "PaymentMethod",
    "MonthlyCharges",
    "TotalCharges"
]

@app.get("/")
def home():
    return {
        "message": "Customer Churn Prediction API is running",
        "model": "XGBoost"
    }


@app.get("/health")
def health():
    return {
        "status": "healthy",
        "model_loaded": model is not None
    }


@app.post("/predict")
def predict(data: dict[str, Any]):

    try:
        # Validate input
        missing_fields = [
            field for field in REQUIRED_FIELDS
            if field not in data
        ]

        if missing_fields:
            raise HTTPException(
                status_code=422,
                detail=f"Missing fields: {missing_fields}"
            )

        # Prepare input dataframe
        input_df = pd.DataFrame([data])

        input_df = input_df[REQUIRED_FIELDS].copy()

        # Convert numeric columns
        numeric_columns = [
            "SeniorCitizen",
            "tenure",
            "MonthlyCharges",
            "TotalCharges"
        ]

        for col in numeric_columns:
            input_df[col] = pd.to_numeric(
                input_df[col], errors="coerce"
            )

        if input_df[numeric_columns].isnull().any().any():
            raise HTTPException(
                status_code=422,
                detail="Invalid numeric input values"
            )

        # Apply same one-hot encoding as training
        input_df = pd.get_dummies(
            input_df,
            drop_first=True,
            dtype=int
        )

        # Match exact training feature columns
        input_df = input_df.reindex(
            columns=feature_names,
            fill_value=0
        )

        # Make prediction
        prediction = int(model.predict(input_df)[0])

        probability = float(
            model.predict_proba(input_df)[0][1]
        )

        return {
            "prediction": prediction,
            "churn_status": (
                "Yes" if prediction == 1 else "No"
            ),
            "churn_probability": round(probability, 4),
            "model": "XGBoost"
        }

    except HTTPException:
        raise

    except Exception as e:
        raise HTTPException(
            status_code=500,
            detail=str(e)
        )
