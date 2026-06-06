"""Streamlit app for recommending a medical specialist from symptom text."""

from __future__ import annotations

from pathlib import Path
import sys

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from medical_specialist_recommender.config import (
    MIN_USER_TEXT_LENGTH,
    MODEL_PATH,
    TOP_RECOMMENDATION_COUNT,
)
from medical_specialist_recommender.model import (
    load_model,
    recommend_specialists,
    train_and_save_model,
)


@st.cache_resource
def get_model_artifact() -> dict[str, object]:
    """Load the saved model, training it first if no artifact exists yet."""
    if not MODEL_PATH.exists():
        return train_and_save_model(MODEL_PATH)
    return load_model(MODEL_PATH)


st.set_page_config(
    page_title="Doctor Specialist Recommendation",
    layout="centered",
)

st.title("Doctor Specialist Recommendation")
st.write(
    "Describe how you are feeling, and the app will suggest the type of medical "
    "specialist that best matches your symptoms."
)

st.warning(
    "This tool is for educational guidance only and is not a medical diagnosis. "
    "Seek urgent care for severe symptoms such as chest pain, trouble breathing, "
    "stroke symptoms, fainting, or uncontrolled bleeding."
)

artifact = get_model_artifact()

with st.expander("Model details"):
    st.write(f"Training examples: {artifact['training_rows']}")
    st.write(f"Selected model: {artifact['best_model_name']}")
    for model_name, metrics in artifact["metrics"].items():
        st.write(f"{model_name}: {metrics['accuracy']:.1%} test accuracy")

symptom_text = st.text_area(
    "How are you feeling?",
    placeholder="Example: My lower back has been aching for three days and pain shoots down my leg.",
    height=160,
)

if st.button("Recommend specialist", type="primary"):
    if len(symptom_text.strip()) < MIN_USER_TEXT_LENGTH:
        st.error("Please enter a little more detail about your symptoms.")
    else:
        recommendations = recommend_specialists(
            symptom_text,
            artifact,
            top_n=TOP_RECOMMENDATION_COUNT,
        )

        st.subheader("Recommended specialist")
        top_recommendation = recommendations[0]
        st.success(top_recommendation.specialist)

        st.write("Other possible matches:")
        for recommendation in recommendations[1:]:
            st.write(f"- {recommendation.specialist}: {recommendation.score:.0%} match")
