from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

DATA_PATH = BASE_DIR / "data" / "data_B_clean.csv"

TARGET = "Credit_Score"

RANDOM_STATE = 42
TEST_SIZE = 0.2

ARTIFACT_DIR = BASE_DIR / "artifacts"

MLFLOW_TRACKING_URI = "sqlite:///mlflow.db"

MLFLOW_EXPERIMENT = "Credit Score Prediction"