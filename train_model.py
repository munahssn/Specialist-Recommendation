"""Train and save the medical specialist recommendation model."""

from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from medical_specialist_recommender.config import MODEL_PATH
from medical_specialist_recommender.model import train_and_save_model


def main() -> None:
    """Train the classifier and print evaluation metrics."""
    artifact = train_and_save_model(MODEL_PATH)
    print(f"Saved model to: {MODEL_PATH}")
    print(f"Training rows: {artifact['training_rows']}")
    print(f"Best model: {artifact['best_model_name']}")

    for name, metrics in artifact["metrics"].items():
        print(f"{name} accuracy: {metrics['accuracy']:.3f}")


if __name__ == "__main__":
    main()
