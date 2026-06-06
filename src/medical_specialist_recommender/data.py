"""Dataset loading and preparation utilities."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from medical_specialist_recommender.config import (
    DOCTOR_SPECIALIST_PATH,
    ENCODING_FALLBACKS,
    ORIGINAL_DATASET_PATH,
    SPECIALIST_LABEL_FIXES,
    TARGET_COLUMN,
    TEXT_COLUMN,
)
from medical_specialist_recommender.text_processing import clean_text


def read_csv_with_fallback(path: Path, **kwargs: object) -> pd.DataFrame:
    """Read a CSV file, trying known encodings used by the bundled dataset."""
    last_error: UnicodeDecodeError | None = None

    for encoding in ENCODING_FALLBACKS:
        try:
            return pd.read_csv(path, encoding=encoding, **kwargs)
        except UnicodeDecodeError as error:
            last_error = error

    raise UnicodeDecodeError(
        last_error.encoding,
        last_error.object,
        last_error.start,
        last_error.end,
        last_error.reason,
    )


def normalize_label(value: object) -> str:
    """Clean specialist labels and fix small dataset inconsistencies."""
    label = " ".join(str(value).replace("\xa0", " ").split())
    return SPECIALIST_LABEL_FIXES.get(label, label)


def build_symptom_text(row: pd.Series, symptom_columns: list[str]) -> str:
    """Combine all available symptom columns into one training document."""
    symptoms = [
        str(row[column]).strip()
        for column in symptom_columns
        if pd.notna(row[column]) and str(row[column]).strip()
    ]
    return clean_text(" ".join(symptoms))


def load_training_data(
    symptoms_path: Path = ORIGINAL_DATASET_PATH,
    specialist_path: Path = DOCTOR_SPECIALIST_PATH,
) -> pd.DataFrame:
    """Load symptoms, join specialist labels, and return model-ready data."""
    symptoms = read_csv_with_fallback(symptoms_path)
    disease_to_specialist = read_csv_with_fallback(
        specialist_path,
        header=None,
        names=["Disease", TARGET_COLUMN],
    )

    symptoms["Disease"] = symptoms["Disease"].astype(str).str.strip()
    disease_to_specialist["Disease"] = disease_to_specialist["Disease"].astype(str).str.strip()
    disease_to_specialist[TARGET_COLUMN] = disease_to_specialist[TARGET_COLUMN].map(
        normalize_label
    )

    symptom_columns = [column for column in symptoms.columns if column.startswith("Symptom_")]
    symptoms[TEXT_COLUMN] = symptoms.apply(
        build_symptom_text,
        axis=1,
        symptom_columns=symptom_columns,
    )

    training_data = symptoms.merge(disease_to_specialist, on="Disease", how="inner")
    training_data = training_data[[TEXT_COLUMN, TARGET_COLUMN, "Disease"]].dropna()
    return training_data[training_data[TEXT_COLUMN].str.len() > 0].reset_index(drop=True)

