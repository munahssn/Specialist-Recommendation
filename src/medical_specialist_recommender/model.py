"""Model training, persistence, and prediction helpers."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import joblib
import numpy as np
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC
from sklearn.feature_extraction.text import TfidfVectorizer

from medical_specialist_recommender.config import (
    MODEL_PATH,
    RANDOM_STATE,
    TARGET_COLUMN,
    TEST_SIZE,
    TEXT_COLUMN,
    TOP_RECOMMENDATION_COUNT,
)
from medical_specialist_recommender.data import load_training_data
from medical_specialist_recommender.text_processing import clean_text


@dataclass(frozen=True)
class Recommendation:
    """A predicted specialist with a normalized confidence-like score."""

    specialist: str
    score: float


def build_pipeline(classifier: object) -> Pipeline:
    """Create a text-classification pipeline using TF-IDF and a classifier."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=False,
                    ngram_range=(1, 2),
                    min_df=1,
                ),
            ),
            ("classifier", classifier),
        ]
    )


def train_models() -> dict[str, object]:
    """Train candidate models and return the best-performing artifact."""
    data = load_training_data()
    x_train, x_test, y_train, y_test = train_test_split(
        data[TEXT_COLUMN],
        data[TARGET_COLUMN],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data[TARGET_COLUMN],
    )

    candidates = {
        "Multinomial Naive Bayes": build_pipeline(MultinomialNB()),
        "Linear Support Vector Machine": build_pipeline(
            LinearSVC(random_state=RANDOM_STATE, dual="auto")
        ),
    }

    results: dict[str, dict[str, object]] = {}
    best_name = ""
    best_accuracy = -1.0
    best_pipeline: Pipeline | None = None

    for name, pipeline in candidates.items():
        pipeline.fit(x_train, y_train)
        predictions = pipeline.predict(x_test)
        accuracy = accuracy_score(y_test, predictions)
        results[name] = {
            "accuracy": accuracy,
            "classification_report": classification_report(
                y_test,
                predictions,
                zero_division=0,
                output_dict=True,
            ),
        }

        if accuracy > best_accuracy:
            best_name = name
            best_accuracy = accuracy
            best_pipeline = pipeline

    return {
        "model": best_pipeline,
        "best_model_name": best_name,
        "metrics": results,
        "classes": sorted(data[TARGET_COLUMN].unique().tolist()),
        "training_rows": len(data),
    }


def train_and_save_model(model_path: Path = MODEL_PATH) -> dict[str, object]:
    """Train candidate models and save the best model artifact with joblib."""
    artifact = train_models()
    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(artifact, model_path)
    return artifact


def load_model(model_path: Path = MODEL_PATH) -> dict[str, object]:
    """Load a trained model artifact from disk."""
    return joblib.load(model_path)


def _normalize_scores(scores: np.ndarray) -> np.ndarray:
    """Convert model scores to a stable 0-1 range for display."""
    scores = np.asarray(scores, dtype=float)
    if scores.size == 0:
        return scores

    min_score = scores.min()
    max_score = scores.max()
    if np.isclose(min_score, max_score):
        return np.ones_like(scores)

    return (scores - min_score) / (max_score - min_score)


def recommend_specialists(
    symptom_text: str,
    artifact: dict[str, object],
    top_n: int = TOP_RECOMMENDATION_COUNT,
) -> list[Recommendation]:
    """Return the top specialist recommendations for a symptom description."""
    model: Pipeline = artifact["model"]
    cleaned_text = clean_text(symptom_text)
    classifier = model.named_steps["classifier"]
    classes = model.classes_

    if hasattr(classifier, "predict_proba"):
        normalized_scores = model.predict_proba([cleaned_text])[0]
    else:
        raw_scores = model.decision_function([cleaned_text])[0]
        normalized_scores = _normalize_scores(raw_scores)
    top_indices = np.argsort(normalized_scores)[::-1][:top_n]

    return [
        Recommendation(
            specialist=str(classes[index]),
            score=float(normalized_scores[index]),
        )
        for index in top_indices
    ]
