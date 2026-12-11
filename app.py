from pathlib import Path

import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import joblib

from scipy.fft import rfft, rfftfreq

from src.data_loader import (
    get_available_records,
    load_ecg,
    load_annotations
)
from src.preprocessing import preprocess_ecg
from src.feature_extraction import extract_beat_features


# 1. PAGE CONFIGURATION

st.set_page_config(
    page_title="CardioSense AI",
    page_icon="❤️",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
OUTPUT_DIR = BASE_DIR / "outputs"

FS_EXPECTED = 360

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

BEAT_SYMBOLS = set(CLASS_MAPPING.keys()) | {
    "F", "/", "f", "Q", "B", "r", "n"
}

CLASS_ORDER = [
    "Normal",
    "Supraventricular",
    "Ventricular"
]


# 2. LOAD MODEL

@st.cache_resource
def load_trained_model():

    possible_paths = [
        MODEL_DIR / "ecg_model_v3.pkl",
        MODEL_DIR / "ecg_model_smote.pkl"
    ]

    for model_path in possible_paths:

        if model_path.exists():

            bundle = joblib.load(model_path)

            if not isinstance(bundle, dict):
                raise ValueError("Invalid model bundle format.")

            model = bundle["model"]

            if model.n_features_in_ != 288:
                raise ValueError(
                    f"Model expects {model.n_features_in_} features, "
                    "but this dashboard requires Version 3 with 288 features."
                )

            if bundle.get("sampling_rate") != FS_EXPECTED:
                raise ValueError("Model sampling rate is not 360 Hz.")

            return bundle, model_path

    return None, None


# 3. LOAD ECG RECORD

@st.cache_data
def load_record(record_id):

    signal, fs = load_ecg(record_id)

    if fs != FS_EXPECTED:
        raise ValueError(
            f"Expected 360 Hz but received {fs} Hz."
        )

    ann_samples, ann_symbols = load_annotations(record_id)

    filtered_signal = preprocess_ecg(signal, fs)

    return (
        np.asarray(signal, dtype=float),
        filtered_signal,
        fs,
        np.asarray(ann_samples),
        np.asarray(ann_symbols)
    )

# 4. EXTRACT FEATURES AND PREDICT

def analyze_record(
    filtered_signal,
    ann_samples,
    ann_symbols,
    fs,
    model
):

    features_list = []
    actual_labels = []
    beat_positions = []
    beat_symbols = []

    previous_peak = None

    for sample, symbol in zip(ann_samples, ann_symbols):

        sample = int(sample)
        symbol = str(symbol)

        if previous_peak is None:
            previous_rr = 0.0
        else:
            previous_rr = (sample - previous_peak) / fs

        # Update previous beat using all beat annotations.
        if symbol in BEAT_SYMBOLS:
            previous_peak = sample

        # Keep only the three trained classes.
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

        if len(features) != 288:
            continue

        features_list.append(features)
        actual_labels.append(CLASS_MAPPING[symbol])
        beat_positions.append(sample)
        beat_symbols.append(symbol)

    if not features_list:
        return None

    X = np.asarray(features_list, dtype=np.float32)

    predictions = model.predict(X)

    probabilities = None

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)

    results = pd.DataFrame({
        "Time (seconds)": np.asarray(beat_positions) / fs,
        "Beat Symbol": beat_symbols,
        "Actual Class": actual_labels,
        "Predicted Class": predictions
    })

    if probabilities is not None:

        results["Confidence (%)"] = (
            np.max(probabilities, axis=1) * 100
        ).round(2)

    return results, X


# 5. MAIN HEADER

st.title("❤️ CardioSense AI")

st.subheader("AI-Based ECG Signal Analyzer")

st.caption(
    "Advanced Signals and Systems Project | "
    "MIT-BIH Arrhythmia Database | Random Forest"
)

st.divider()


# 6. MODEL STATUS

try:

    bundle, model_path = load_trained_model()

    if bundle is None:
        st.error(
            "Trained Version 3 model not found. "
            "Check your models folder."
        )
        st.stop()

    model = bundle["model"]

    st.success(
        f"Version 3 model loaded successfully: {model_path.name}"
    )

except Exception as error:

    st.error(f"Model loading error: {error}")
    st.stop()


# 7. SELECT MIT-BIH RECORD

st.header("1. ECG Record Selection")

try:

    records = get_available_records()

    if not records:
        st.error("No MIT-BIH records found.")
        st.stop()

    selected_record = st.selectbox(
        "Select MIT-BIH ECG Record",
        records
    )

    with st.spinner("Loading and preprocessing ECG record..."):

        raw_signal, filtered_signal, fs, ann_samples, ann_symbols = (
            load_record(selected_record)
        )

except Exception as error:

    st.error(f"ECG loading error: {error}")
    st.stop()


duration = len(raw_signal) / fs

st.write(f"**Selected Record:** {selected_record}")

st.write(f"**Sampling Frequency:** {fs} Hz")

st.write(f"**Signal Duration:** {duration / 60:.2f} minutes")

st.write(f"**Total Annotations:** {len(ann_samples)}")


# 8. SIGNAL INFORMATION

st.divider()

st.header("2. ECG Signal Information")

target_positions = [
    int(sample)
    for sample, symbol in zip(ann_samples, ann_symbols)
    if str(symbol) in CLASS_MAPPING
]

target_symbols = [
    str(symbol)
    for symbol in ann_symbols
    if str(symbol) in CLASS_MAPPING
]

col1, col2, col3, col4 = st.columns(4)

col1.metric("Sampling Rate", f"{fs} Hz")

col2.metric("Signal Samples", f"{len(raw_signal):,}")

col3.metric("Target Heartbeats", len(target_positions))

col4.metric("Duration", f"{duration:.1f} sec")


# 9. SIGNAL WINDOW

st.divider()

st.header("3. ECG Signal Visualization")

window_seconds = st.slider(
    "Signal Window (seconds)",
    min_value=5,
    max_value=30,
    value=10
)

max_start = max(0.0, duration - window_seconds)

start_time = st.slider(
    "Start Time (seconds)",
    min_value=0.0,
    max_value=float(max_start),
    value=0.0,
    step=1.0
)

start_sample = int(start_time * fs)
end_sample = min(
    len(raw_signal),
    start_sample + int(window_seconds * fs)
)

time_axis = np.arange(start_sample, end_sample) / fs

raw_window = raw_signal[start_sample:end_sample]
filtered_window = filtered_signal[start_sample:end_sample]

window_annotations = [
    sample for sample in target_positions
    if start_sample <= sample < end_sample
]

fig, ax = plt.subplots(figsize=(14, 4))

ax.plot(
    time_axis,
    raw_window,
    linewidth=0.8,
    label="Raw ECG",
    alpha=0.6
)

ax.plot(
    time_axis,
    filtered_window,
    linewidth=0.9,
    label="Filtered ECG"
)

if window_annotations:

    ax.scatter(
        np.asarray(window_annotations) / fs,
        filtered_signal[window_annotations],
        color="red",
        s=20,
        label="Annotated Beats",
        zorder=3
    )

ax.set_title(f"ECG Signal - Record {selected_record}")
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude (mV)")
ax.legend()
ax.grid(alpha=0.25)

st.pyplot(fig)
plt.close(fig)



# 10. FILTERED SIGNAL

st.divider()

st.header("4. Signal Preprocessing")

st.write("""
The ECG signal is processed using:

- Butterworth Bandpass Filter: 0.5–40 Hz
- Notch Filter: 50 Hz
- Forward-backward filtering to reduce phase distortion.
""")

fig, ax = plt.subplots(figsize=(14, 4))

ax.plot(
    time_axis,
    filtered_window,
    color="green",
    linewidth=0.9
)

ax.set_title("Filtered ECG Signal")
ax.set_xlabel("Time (seconds)")
ax.set_ylabel("Amplitude (mV)")
ax.grid(alpha=0.25)

st.pyplot(fig)
plt.close(fig)


# 11. FREQUENCY ANALYSIS

st.divider()

st.header("5. Frequency Domain Analysis")

if len(filtered_window) > 1:

    centered_signal = (
        filtered_window - np.mean(filtered_window)
    )

    fft_values = np.abs(rfft(centered_signal))

    frequencies = rfftfreq(
        len(centered_signal),
        d=1 / fs
    )

    fig, ax = plt.subplots(figsize=(14, 4))

    ax.plot(frequencies, fft_values)

    ax.set_xlim(0, 60)
    ax.set_title("ECG Frequency Spectrum")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Magnitude")
    ax.grid(alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)


# 12. HEART RATE ANALYSIS

st.divider()

st.header("6. Heart Rate Analysis")

if len(target_positions) > 1:

    rr_intervals = (
        np.diff(target_positions) / fs
    )

    valid_rr = rr_intervals[
        (rr_intervals > 0) & (rr_intervals < 3)
    ]

    if len(valid_rr) > 0:

        heart_rates = 60 / valid_rr

        average_hr = float(np.mean(heart_rates))
        minimum_hr = float(np.min(heart_rates))
        maximum_hr = float(np.max(heart_rates))

        c1, c2, c3 = st.columns(3)

        c1.metric("Average Heart Rate", f"{average_hr:.1f} BPM")
        c2.metric("Minimum Heart Rate", f"{minimum_hr:.1f} BPM")
        c3.metric("Maximum Heart Rate", f"{maximum_hr:.1f} BPM")

        fig, ax = plt.subplots(figsize=(12, 4))

        ax.plot(
            np.asarray(target_positions[1:])[:len(heart_rates)] / fs,
            heart_rates,
            linewidth=0.8
        )

        ax.set_title("Beat-to-Beat Heart Rate")
        ax.set_xlabel("Time (seconds)")
        ax.set_ylabel("Heart Rate (BPM)")
        ax.grid(alpha=0.25)

        st.pyplot(fig)
        plt.close(fig)

    else:
        st.info("Not enough valid RR intervals.")

else:
    st.info("Not enough heartbeat annotations.")


# 13. AI CLASSIFICATION

st.divider()

st.header("7. AI-Based Arrhythmia Classification")

st.write(
    "The selected MIT-BIH record is analyzed using "
    "the trained Version 3 Random Forest model."
)

if st.button("Run ECG Analysis", type="primary"):

    with st.spinner("Extracting 288 features and predicting beats..."):

        try:

            analysis = analyze_record(
                filtered_signal,
                ann_samples,
                ann_symbols,
                fs,
                model
            )

            if analysis is None:

                st.warning(
                    "No valid heartbeat features could be extracted."
                )

            else:

                results, feature_matrix = analysis

                st.session_state["ecg_results"] = results
                st.session_state["ecg_features"] = feature_matrix
                st.session_state["ecg_record"] = str(selected_record)

                st.success("ECG analysis completed!")

        except Exception as error:

            st.error(f"Analysis error: {error}")


# 14. DISPLAY PREDICTIONS

if (
    "ecg_results" in st.session_state
    and st.session_state.get("ecg_record") == str(selected_record)
):

    results = st.session_state["ecg_results"]

    st.subheader("Beat Classification Results")

    c1, c2, c3 = st.columns(3)

    c1.metric("Analyzed Beats", len(results))

    c2.metric(
        "Correct Predictions",
        int(
            (
                results["Actual Class"]
                == results["Predicted Class"]
            ).sum()
        )
    )

    c3.metric(
        "Prediction Agreement",
        f"{(
            results['Actual Class']
            == results['Predicted Class']
        ).mean() * 100:.2f}%"
    )

    st.dataframe(
        results,
        use_container_width=True,
        hide_index=True
    )

    st.download_button(
        "Download ECG Analysis Results",
        data=results.to_csv(index=False),
        file_name=f"cardiosense_record_{selected_record}.csv",
        mime="text/csv"
    )

    # Prediction distribution

    st.subheader("Predicted Class Distribution")

    prediction_counts = (
        results["Predicted Class"]
        .value_counts()
        .reindex(CLASS_ORDER, fill_value=0)
    )

    fig, ax = plt.subplots(figsize=(9, 4))

    ax.bar(
        prediction_counts.index,
        prediction_counts.values
    )

    ax.set_title("Predicted Heartbeat Classes")
    ax.set_xlabel("Class")
    ax.set_ylabel("Number of Beats")
    ax.grid(axis="y", alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)

    # Confusion matrix for the selected record

    st.subheader("Record-Level Confusion Matrix")

    from sklearn.metrics import confusion_matrix

    matrix = confusion_matrix(
        results["Actual Class"],
        results["Predicted Class"],
        labels=CLASS_ORDER
    )

    fig, ax = plt.subplots(figsize=(7, 5))

    image = ax.imshow(matrix, cmap="Blues")

    ax.set_xticks(range(3))
    ax.set_yticks(range(3))

    ax.set_xticklabels(CLASS_ORDER, rotation=20)
    ax.set_yticklabels(CLASS_ORDER)

    ax.set_xlabel("Predicted Class")
    ax.set_ylabel("Actual Class")
    ax.set_title("Record-Level Confusion Matrix")

    for i in range(3):
        for j in range(3):
            ax.text(
                j,
                i,
                str(matrix[i, j]),
                ha="center",
                va="center"
            )

    fig.colorbar(image, ax=ax)

    st.pyplot(fig)
    plt.close(fig)


# 15. MODEL PERFORMANCE

st.divider()

st.header("8. Model Performance Comparison")

metrics = pd.DataFrame({
    "Version": ["Version 1", "Version 2", "Version 3"],
    "Features": [258, 258, 288],
    "Accuracy (%)": [86.62, 84.17, 83.39],
    "Macro F1": [0.4384, 0.5030, 0.5210],
    "S-class F1": [0.02, 0.22, 0.27]
})

st.dataframe(
    metrics,
    use_container_width=True,
    hide_index=True
)

left, right = st.columns(2)

with left:

    fig, ax = plt.subplots()

    ax.bar(
        metrics["Version"],
        metrics["Accuracy (%)"]
    )

    ax.set_title("Accuracy Comparison")
    ax.set_ylabel("Accuracy (%)")
    ax.set_ylim(0, 100)
    ax.grid(axis="y", alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)

with right:

    fig, ax = plt.subplots()

    ax.bar(
        metrics["Version"],
        metrics["Macro F1"]
    )

    ax.set_title("Macro F1-score Comparison")
    ax.set_ylabel("Macro F1")
    ax.set_ylim(0, 0.6)
    ax.grid(axis="y", alpha=0.25)

    st.pyplot(fig)
    plt.close(fig)


# 16. PROJECT INFORMATION

st.divider()

st.header("9. Project Insights")

st.write("""
- MIT-BIH Arrhythmia Database is used for ECG analysis.
- Butterworth and Notch filters are applied for noise reduction.
- Version 3 uses 288 extracted ECG features.
- SMOTE is applied during model training to address class imbalance.
- Random Forest is used for heartbeat classification.
- Subject-wise separation is used for model evaluation.
""")

st.info(
    "Version 3 achieved 83.39% accuracy and a 0.5210 Macro F1-score. "
    "It has the highest Macro F1 among the three tested versions."
)

# st.warning(
#     "This is an educational and research prototype, "
#     "not a clinically validated diagnostic system. "
#     "Predictions must not be used for medical decisions."
# )

# st.caption(
#     "CardioSense AI | Signals and Systems Advanced Project"
# )
