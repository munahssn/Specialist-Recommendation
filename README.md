# Doctor Specialist Recommendation

A Streamlit app that recommends a medical specialist from a user's symptom text.
It uses pandas for dataset handling and scikit-learn for TF-IDF text
classification.

## Project structure

- `app.py`: Streamlit user interface.
- `train_model.py`: Trains and saves the best model.
- `src/medical_specialist_recommender/`: Reusable data, text cleaning, and model code.
- `dataset/`: Source CSV/XLSX files.
- `models/specialist_recommender.joblib`: Saved trained model artifact.
- `tests/`: Unit tests for preprocessing and dataset preparation.

## Run in VS Code

Open this folder in VS Code, then run these commands in the terminal:

```powershell
python -m pip install -r requirements.txt
python train_model.py
python -m streamlit run app.py
```

Then open the local URL Streamlit prints, usually:

```text
http://localhost:8501
```

## Run tests

```powershell
python -m pytest -q
```

## Model notes

The training script builds symptom text from `Original_Dataset.csv`, joins each
disease to its specialist using `Doctor_Versus_Disease.csv`, cleans the text,
then compares:

- Multinomial Naive Bayes
- Linear Support Vector Machine

The best model is saved with joblib and reused by the Streamlit app.

This is an educational recommendation tool, not a medical diagnosis system.
