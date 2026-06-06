"""Project-level constants used by the training pipeline and Streamlit app."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_DIR = PROJECT_ROOT / "dataset"
MODEL_DIR = PROJECT_ROOT / "models"
MODEL_PATH = MODEL_DIR / "specialist_recommender.joblib"

ORIGINAL_DATASET_PATH = DATASET_DIR / "Original_Dataset.csv"
DOCTOR_SPECIALIST_PATH = DATASET_DIR / "Doctor_Versus_Disease.csv"

RANDOM_STATE = 42
TEST_SIZE = 0.2
MIN_USER_TEXT_LENGTH = 8
TOP_RECOMMENDATION_COUNT = 3

TEXT_COLUMN = "symptom_text"
TARGET_COLUMN = "Specialist"

ENCODING_FALLBACKS = ("utf-8", "latin1")

SPECIALIST_LABEL_FIXES = {
    "Cardiologist": "Cardiologist",
    "Dermatologists": "Dermatologist",
    "Gastroenterologist": "Gastroenterologist",
    "Gastroenterologist\xa0": "Gastroenterologist",
    "hepatologist": "Hepatologist",
    "Internal Medcine": "Internal Medicine",
    "Rheumatologists": "Rheumatologist",
    "Tuberculosis": "Pulmonologist",
}

