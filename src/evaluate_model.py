
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
import joblib

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    accuracy_score
)

BASE_DIR = Path(__file__).resolve().parent.parent

MODEL_PATH = BASE_DIR / "models" / "ecg_model.pkl"
OUTPUT_DIR = BASE_DIR / "outputs"
OUTPUT_DIR.mkdir(exist_ok=True)

def evaluate_saved_model():

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Train the model first using train_model.py"
        )

    bundle = joblib.load(MODEL_PATH)
    model = bundle["model"]

    print("Model loaded successfully.")

    print("Classes:", model.classes_)
    print("Feature count:", model.n_features_in_)

    print(
        "\nNote: Use the same patient-independent test set "
        "used during training for valid evaluation."
    )

if __name__ == "__main__":
    evaluate_saved_model()