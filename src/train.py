from dataclasses import dataclass

import joblib
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.model_selection import train_test_split

from src.config import MODEL_PATH, TEST_SIZE, RANDOM_STATE
from src.data_loader import load_dataset
from src.preprocess import build_pipeline


@dataclass
class TrainResult:
    accuracy: float
    precision: float
    recall: float
    f1: float


def train_model() -> TrainResult:
    """
    Train model, evaluate on test split, and save model.
    """
    X, y = load_dataset()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    model = build_pipeline()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    result = TrainResult(
        accuracy=accuracy_score(y_test, y_pred),
        precision=precision_score(y_test, y_pred, zero_division=0),
        recall=recall_score(y_test, y_pred, zero_division=0),
        f1=f1_score(y_test, y_pred, zero_division=0),
    )

    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, MODEL_PATH)

    return result