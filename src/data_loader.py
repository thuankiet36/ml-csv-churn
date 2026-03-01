import pandas as pd

from src.config import DATA_PATH, TARGET_COLUMN

def load_dataset() -> tuple[pd.DataFrame, pd.Series]:
    """
    Load CSV dataset and split into features/target.
    """
    if not DATA_PATH.exists():
        raise FileNotFoundError(f"Dataset not found: {DATA_PATH}")
    
    df = pd.read_csv(DATA_PATH)
    
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Target column '{TARGET_COLUMN}' not found in CSV")
    
    X = df.drop(columns=[TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    return X, y
