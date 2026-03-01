from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "customers.csv"
MODEL_PATH = BASE_DIR / "models" / "churn_model.pkl"

TARGET_COLUMN = "churn"
TEST_SIZE = 0.2
RANDOM_STATE = 42