import joblib
import pandas as pd

from src.config import MODEL_PATH


def predict_single(sample: dict) -> int:
    """
    Predict a single customer churn result.
    Returns 0 or 1.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    input_df = pd.DataFrame([sample])
    prediction = model.predict(input_df)[0]

    return int(prediction)


def predict_proba_single(sample: dict) -> float:
    """
    Predict churn probability for a single customer.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)

    input_df = pd.DataFrame([sample])
    probability = model.predict_proba(input_df)[0][1]

    return float(probability)