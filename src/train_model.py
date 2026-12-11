from pathlib import Path
import json

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
    f1_score
)
from sklearn.model_selection import GroupShuffleSplit

from src.data_loader import (
    get_available_records,
    load_ecg,
    load_annotations
)
from src.preprocessing import preprocess_ecg
from src.feature_extraction import extract_beat_features


# 1. PROJECT PATHS AND SETTINGS
BASE_DIR = Path(__file__).resolve().parent.parent

OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

SAMPLING_RATE = 360

PRE_SECONDS = 0.25
POST_SECONDS = 0.45

RANDOM_STATE = 42

CLASS_MAPPING = {
    "N": "Normal",
    "L": "Normal",
    "R": "Normal",
    "e": "Normal",
    "j": "Normal",

    "A": "Supraventricular",
    "a": "Supraventricular",
    "J": "Supraventricular",
    "S": "Supraventricular",

    "V": "Ventricular",
    "E": "Ventricular"
}

# Beat annotations used to maintain previous RR interval.
BEAT_SYMBOLS = set(CLASS_MAPPING.keys()) | {
    "F", "/", "f", "Q", "B", "r", "n"
}

CLASS_ORDER = [
    "Normal",
    "Supraventricular",
    "Ventricular"
]



# 2. SUBJECT GROUPING

def get_subject_group(record_id):
    """
    Records 201 and 202 belong to the same subject.
    Keep them together during train/test splitting.
    """
    if record_id in ["201", "202"]:
        return "subject_201_202"

    return f"subject_{record_id}"



# 3. PREPARE ECG DATASET

def prepare_dataset():

    X = []
    y = []
    groups = []
    record_ids = []

    records = get_available_records()

    print("Available records:", len(records))

    for record_id in records:

        print(f"Processing record: {record_id}")

        try:
            signal, fs = load_ecg(record_id)

            if fs != SAMPLING_RATE:
                print(
                    f"Skipping {record_id}: "
                    f"Expected {SAMPLING_RATE} Hz, got {fs} Hz"
                )
                continue

            filtered_signal = preprocess_ecg(signal, fs)

            ann_samples, ann_symbols = load_annotations(record_id)

            previous_peak = None

            for sample, symbol in zip(
              ann_samples,
               ann_symbols
                  ):

                # Calculate RR interval using the previous beat.
                if previous_peak is None:
                    previous_rr = 0.0
                else:
                    previous_rr = (
                        sample - previous_peak
                    ) / fs

               
                # including beats that are not in our target classes.
                if symbol in BEAT_SYMBOLS:
                    previous_peak = sample

                # Keep only N, S and V heartbeat categories.
                if symbol not in CLASS_MAPPING:
                    continue

                features = extract_beat_features(
                    filtered_signal,
                    sample,
                    fs,
                    previous_rr
                )

                if features is None:
                    continue

                X.append(features)
                y.append(CLASS_MAPPING[symbol])
                groups.append(get_subject_group(record_id))
                record_ids.append(str(record_id))

        except Exception as error:
            print(
                f"Error processing record {record_id}: {error}"
            )
            continue

    if not X:
        raise ValueError(
            "No ECG features were extracted. "
            "Check your dataset and source files."
        )

    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(y)
    groups = np.asarray(groups)
    record_ids = np.asarray(record_ids)

    print("\nDataset shape:", X.shape)

    print("\nOriginal class distribution:")
    print(pd.Series(y).value_counts())

    return X, y, groups, record_ids


# 4. SUBJECT-WISE TRAIN / TEST SPLIT

def split_dataset(X, y, groups, record_ids):

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )

    train_indices, test_indices = next(
        splitter.split(X, y, groups)
    )

    X_train = X[train_indices]
    X_test = X[test_indices]

    y_train = y[train_indices]
    y_test = y[test_indices]

    train_groups = groups[train_indices]
    test_groups = groups[test_indices]

    train_record_ids = sorted(set(record_ids[train_indices].tolist()))
    test_record_ids = sorted(set(record_ids[test_indices].tolist()))

    if set(train_groups).intersection(set(test_groups)):
        raise ValueError(
            "Subject leakage detected between training and testing!"
        )

    # Check that all classes are represented in both sets.
    for class_name in CLASS_ORDER:

        if class_name not in y_train:
            raise ValueError(
                f"{class_name} is missing from training data."
            )

        if class_name not in y_test:
            raise ValueError(
                f"{class_name} is missing from testing data."
            )

    print("\nTraining records:", train_record_ids)
    print("Testing records:", test_record_ids)
    print("\nTraining samples:", len(X_train))
    print("Testing samples:", len(X_test))

    print("Training subjects:", len(set(train_groups)))
    print("Testing subjects:", len(set(test_groups)))

    print("\nTraining class distribution:")
    print(pd.Series(y_train).value_counts())

    print("\nTesting class distribution:")
    print(pd.Series(y_test).value_counts())

    return (
        X_train, X_test, y_train, y_test,
        train_record_ids, test_record_ids
    )


# 5. APPLY SMOTE TO TRAINING DATA ONLY

def apply_smote(X_train, y_train):

    print("\nApplying SMOTE to training data...")

    print("\nBefore SMOTE:")
    print(pd.Series(y_train).value_counts())

    # k_neighbors=5 requires at least 6 examples
    # in each class being oversampled.
    smote = SMOTE(
        sampling_strategy="not majority",
        random_state=RANDOM_STATE,
        k_neighbors=5
    )

    X_resampled, y_resampled = smote.fit_resample(
        X_train,
        y_train
    )

    print("\nAfter SMOTE:")
    print(pd.Series(y_resampled).value_counts())

    print("\nResampled training shape:", X_resampled.shape)

    return X_resampled, y_resampled


# 6. TRAIN RANDOM FOREST

def train_random_forest(X_train, y_train):

    print("\nTraining SMOTE + Random Forest...")

    model = RandomForestClassifier(
        n_estimators=300,
        max_depth=20,
        min_samples_split=5,
        min_samples_leaf=2,
        max_features="sqrt",
        class_weight=None,
        random_state=RANDOM_STATE,
        n_jobs=-1
    )

    model.fit(X_train, y_train)

    print("Model training completed!")

    return model


# 7. EVALUATE MODEL

def evaluate_model(model, X_test, y_test, test_record_ids_for_samples):

    predictions = model.predict(X_test)

    accuracy = accuracy_score(
        y_test,
        predictions
    )

    macro_f1 = f1_score(
        y_test,
        predictions,
        average="macro"
    )

    report = classification_report(
        y_test,
        predictions,
        labels=CLASS_ORDER,
        target_names=CLASS_ORDER,
        zero_division=0
    )

    matrix = confusion_matrix(
        y_test,
        predictions,
        labels=CLASS_ORDER
    )

    print("\n" + "=" * 55)
    print("SMOTE + RANDOM FOREST EVALUATION")
    print("=" * 55)

    print(f"\nAccuracy: {accuracy * 100:.2f}%")
    print(f"Macro F1-score: {macro_f1:.4f}")

    print("\nClassification Report:\n")
    print(report)

    print("\nConfusion Matrix:\n")
    print(matrix)

    # Save classification report.
    report_path = OUTPUT_DIR / "classification_report_smote.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write("SMOTE + RANDOM FOREST RESULTS\n\n")
        file.write(f"Accuracy: {accuracy * 100:.2f}%\n")
        file.write(f"Macro F1-score: {macro_f1:.4f}\n\n")
        file.write(report)
        file.write("\nConfusion Matrix:\n")
        file.write(np.array2string(matrix))

    print("\nClassification report saved:", report_path)

    # Save confusion matrix image.
    display = ConfusionMatrixDisplay(
        confusion_matrix=matrix,
        display_labels=CLASS_ORDER
    )

    fig, ax = plt.subplots(figsize=(9, 7))

    display.plot(
        ax=ax,
        cmap="Blues",
        values_format="d",
        xticks_rotation=20
    )

    ax.set_title("SMOTE + Random Forest Confusion Matrix")
    plt.tight_layout()

    matrix_path = OUTPUT_DIR / "confusion_matrix_smote.png"

    plt.savefig(matrix_path, dpi=300)
    plt.close(fig)

    print("Confusion matrix saved:", matrix_path)

    # Save predictions for further analysis.
    prediction_df = pd.DataFrame({
        "Record_ID": test_record_ids_for_samples,
        "Actual": y_test,
        "Predicted": predictions
    })

    prediction_path = OUTPUT_DIR / "test_predictions_smote.csv"

    prediction_df.to_csv(
        prediction_path,
        index=False
    )

    print("Test predictions saved:", prediction_path)

    return accuracy, macro_f1


# 8. SAVE TRAINED MODEL

def save_model(model, accuracy, macro_f1, train_record_ids, test_record_ids):

    model_bundle = {
        "model": model,
        "sampling_rate": SAMPLING_RATE,
        "pre_seconds": PRE_SECONDS,
        "post_seconds": POST_SECONDS,
        "classes": CLASS_ORDER,
        "feature_count": model.n_features_in_,
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "method": "SMOTE + Random Forest",
        "train_record_ids": train_record_ids,
        "test_record_ids": test_record_ids,
        "split_method": "GroupShuffleSplit",
        "random_state": RANDOM_STATE
    }

    model_path = MODEL_DIR / "ecg_model_smote.pkl"

    joblib.dump(
        model_bundle,
        model_path
    )

    print("\nModel saved:", model_path)


# 9. MAIN EXECUTION

def main():

    # Step 1: Extract ECG features.
    X, y, groups, record_ids = prepare_dataset()

    # Step 2: Split by subject.
    (
        X_train, X_test, y_train, y_test,
        train_record_ids, test_record_ids
    ) = split_dataset(X, y, groups, record_ids)

    # Step 3: Apply SMOTE only to training data.
    X_resampled, y_resampled = apply_smote(
        X_train,
        y_train
    )

    # Step 4: Train Random Forest.
    model = train_random_forest(
        X_resampled,
        y_resampled
    )

    # Step 5: Evaluate on original, untouched test data.
    # Recreate the same deterministic split indices for the per-beat record labels.
    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=0.20,
        random_state=RANDOM_STATE
    )
    _, test_indices = next(splitter.split(X, y, groups))
    test_record_ids_for_samples = record_ids[test_indices]

    accuracy, macro_f1 = evaluate_model(
        model,
        X_test,
        y_test,
        test_record_ids_for_samples
    )

    # Step 6: Save trained model.
    # Persist exact split membership so the dashboard can identify held-out records.
    split_info = {
        "train_record_ids": train_record_ids,
        "test_record_ids": test_record_ids,
        "random_state": RANDOM_STATE,
        "test_size": 0.20,
        "split_method": "GroupShuffleSplit",
        "sampling_rate": SAMPLING_RATE,
        "feature_count": int(model.n_features_in_),
        "classes": CLASS_ORDER
    }
    split_path = OUTPUT_DIR / "dataset_split.json"
    with open(split_path, "w", encoding="utf-8") as split_file:
        json.dump(split_info, split_file, indent=4)
    print("Dataset split saved:", split_path)

    save_model(
        model,
        accuracy,
        macro_f1,
        train_record_ids,
        test_record_ids
    )

    print("\n" + "=" * 55)
    print("SMOTE + RANDOM FOREST TRAINING COMPLETED")
    print("=" * 55)


if __name__ == "__main__":
    main()