import joblib
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split

from src.config import MODEL_PATH, TEST_SIZE, RANDOM_STATE
from src.data_loader import load_dataset


def evaluate_saved_model() -> None:
    """
    Load saved model and print detailed evaluation.
    """
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}")

    model = joblib.load(MODEL_PATH)
    X, y = load_dataset()

    _, X_test, _, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )

    y_pred = model.predict(X_test)

    print("=== CONFUSION MATRIX ===")
    print(confusion_matrix(y_test, y_pred))
    print()

    print("=== CLASSIFICATION REPORT ===")
    print(classification_report(y_test, y_pred, zero_division=0))