from medical_specialist_recommender.data import load_training_data, normalize_label
from medical_specialist_recommender.text_processing import clean_text


def test_clean_text_lowercases_removes_punctuation_and_stopwords():
    text = "The lower-back pain is shooting down my leg!"

    assert clean_text(text) == "lower back pain shooting down leg"


def test_normalize_label_fixes_dataset_inconsistencies():
    assert normalize_label("Gastroenterologist\xa0") == "Gastroenterologist"
    assert normalize_label("Internal Medcine") == "Internal Medicine"
    assert normalize_label("hepatologist") == "Hepatologist"


def test_load_training_data_builds_symptom_text_and_targets():
    data = load_training_data()

    assert {"symptom_text", "Specialist", "Disease"}.issubset(data.columns)
    assert not data.empty
    assert data["symptom_text"].str.len().min() > 0
    assert "Internal Medicine" in set(data["Specialist"])
