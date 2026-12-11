import json
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay,
)

from src.data_loader import get_available_records, load_ecg, load_annotations
from src.preprocessing import preprocess_ecg
from src.feature_extraction import extract_beat_features


# PAGE CONFIGURATION + THEME
st.set_page_config(
    page_title="CardioSense AI | ECG Intelligence",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded",
)

BASE_DIR = Path(__file__).resolve().parent
OUTPUT_DIR = BASE_DIR / "outputs"
MODEL_DIR = BASE_DIR / "models"

CLASS_MAPPING = {
    "N": "Normal", "L": "Normal", "R": "Normal", "e": "Normal", "j": "Normal",
    "A": "Supraventricular", "a": "Supraventricular",
    "J": "Supraventricular", "S": "Supraventricular",
    "V": "Ventricular", "E": "Ventricular",
}
BEAT_SYMBOLS = set(CLASS_MAPPING) | {"F", "/", "f", "Q", "B", "r", "n"}
CLASS_ORDER = ["Normal", "Supraventricular", "Ventricular"]

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Manrope:wght@500;600;700;800&display=swap');
    :root { color-scheme: dark; }
    html, body, [class*="css"] { font-family: 'DM Sans', sans-serif; }
    .stApp, [data-testid="stAppViewContainer"] {
        background: radial-gradient(circle at 85% 0%, #17365a 0%, #0b1424 42%, #080f1b 100%);
        color: #e8f1fb;
    }
    [data-testid="stHeader"] { background: rgba(7, 15, 27, .88); }
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #101d31 0%, #0a1322 100%);
        border-right: 1px solid rgba(89, 180, 220, .22);
    }
    [data-testid="stSidebar"] * { color: #e8f1fb !important; }
    .block-container { padding-top: 1.25rem; padding-bottom: 2.5rem; max-width: 1600px; }
    .hero {
        background: linear-gradient(115deg, rgba(13, 31, 54, .98) 0%, rgba(14, 57, 78, .98) 55%, rgba(20, 112, 130, .96) 100%);
        padding: 27px 32px; border-radius: 18px; color: white;
        border: 1px solid rgba(93, 219, 235, .35);
        box-shadow: 0 16px 45px rgba(0, 0, 0, .30), inset 0 1px 0 rgba(255,255,255,.06);
        margin-bottom: 22px; position: relative;
    }
    .hero h1 { color: #f7fbff; font-family: 'Manrope', sans-serif; font-size: 2.25rem; margin: 3px 0 0; letter-spacing: -.04em; }
    .hero p { color: #c5d9e9; margin: 7px 0 0; font-size: .98rem; }
    .eyebrow { color: #68e5e2; font-size: .72rem; letter-spacing: .18em; font-weight: 800; }
    .metric-card, .soft-card {
        background: linear-gradient(145deg, rgba(22, 39, 61, .96), rgba(13, 25, 42, .98));
        border: 1px solid rgba(92, 165, 202, .28); border-radius: 15px;
        box-shadow: 0 8px 24px rgba(0,0,0,.20), inset 0 1px 0 rgba(255,255,255,.035);
    }
    .metric-card { padding: 17px 19px; min-height: 112px; }
    .metric-label { color: #8da9c1; font-size: .76rem; font-weight: 700; letter-spacing: .08em; }
    .metric-value { color: #f4f9ff; font-family: 'Manrope', sans-serif; font-size: 1.8rem; font-weight: 800; margin-top: 7px; }
    .metric-note { color: #8ca5ba; font-size: .74rem; margin-top: 2px; }
    .soft-card { padding: 18px 20px; }
    .section-title { color: #eaf5ff; font-family: 'Manrope', sans-serif; font-weight: 800; font-size: 1.22rem; margin: 8px 0 12px; }
    .status-pill { display:inline-block; padding:5px 10px; border-radius:20px; background:rgba(24, 190, 150, .14); border:1px solid rgba(24,190,150,.35); color:#62e6c3; font-size:.72rem; font-weight:800; }
    .warning-note { background:rgba(174, 123, 30, .13); border:1px solid rgba(236, 183, 77, .35); color:#f1d28b; border-radius:12px; padding:12px 15px; font-size:.84rem; }
    div[data-testid="stMetric"] {
        background: linear-gradient(145deg, #172a42, #101d30);
        border: 1px solid rgba(92, 165, 202, .28); padding: 14px 16px; border-radius: 13px;
    }
    div[data-testid="stMetricLabel"] { color:#9bb4c9; }
    div[data-testid="stMetricValue"] { color:#f4f9ff; }
    .stButton > button, .stDownloadButton > button {
        border-radius: 10px; font-weight: 800; min-height: 2.65rem;
        background: linear-gradient(100deg, #0e9ba8, #397bd5);
        color: white; border: 1px solid rgba(120,225,239,.35);
    }
    .stButton > button:hover, .stDownloadButton > button:hover {
        border-color:#73e5ee; color:white; box-shadow:0 0 18px rgba(43,194,213,.22);
    }
    h1, h2, h3, h4, p, label, .stMarkdown { color: #e7f0fa; }
    [data-testid="stCaptionContainer"] { color:#9ab0c4; }
    [data-baseweb="select"] > div, [data-baseweb="input"] > div {
        background:#13243a; border-color:#34516b; color:#edf6ff;
    }
    [data-testid="stDataFrame"], [data-testid="stTable"] {
        background:#101d30; border:1px solid rgba(92,165,202,.25); border-radius:12px;
    }
    [data-testid="stAlert"] { border-radius:12px; }
    hr { border-color:rgba(112,160,194,.22); }
    footer { visibility:hidden; }
</style>
""", unsafe_allow_html=True)

plt.rcParams.update({
    "figure.facecolor": "#111d2e", "axes.facecolor": "#111d2e",
    "axes.edgecolor": "#426078", "axes.labelcolor": "#b8ccdc",
    "xtick.color": "#a9bfd1", "ytick.color": "#a9bfd1",
    "text.color": "#e7f0fa", "grid.color": "#29445b",
})


# HELPERS
@st.cache_resource
def load_model_bundle(path_string):
    return joblib.load(path_string)


@st.cache_data
def load_record_data(record_id):
    signal, fs = load_ecg(record_id)
    ann_samples, ann_symbols = load_annotations(record_id)
    filtered = preprocess_ecg(signal, fs)
    return (
        np.asarray(signal), np.asarray(filtered), fs,
        np.asarray(ann_samples), list(ann_symbols)
    )


def load_split_info():
    path = OUTPUT_DIR / "dataset_split.json"
    if not path.exists():
        return None
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def metric_card(label, value, note=""):
    st.markdown(
        f"""<div class="metric-card">
        <div class="metric-label">{label}</div>
        <div class="metric-value">{value}</div>
        <div class="metric-note">{note}</div>
        </div>""",
        unsafe_allow_html=True,
    )


def analyze_record(filtered_signal, fs, ann_samples, ann_symbols, model, progress_callback=None):
    """Extract all supported beat features, then predict in one batch.

    Batch prediction is much faster than calling RandomForest.predict once
    for every individual beat.
    """
    feature_rows = []
    metadata_rows = []
    previous_peak = None
    total = max(1, len(ann_samples))

    for index, (sample, symbol) in enumerate(zip(ann_samples, ann_symbols)):
        sample = int(sample)
        previous_rr = 0.0 if previous_peak is None else (sample - previous_peak) / fs

        if symbol in BEAT_SYMBOLS:
            previous_peak = sample

        if symbol in CLASS_MAPPING:
            features = extract_beat_features(filtered_signal, sample, fs, previous_rr)
            if features is not None:
                features = np.asarray(features, dtype=np.float32)
                expected = int(getattr(model, "n_features_in_", len(features)))
                if len(features) != expected:
                    raise ValueError(
                        f"Feature mismatch: extracted {len(features)} features, "
                        f"but model expects {expected}. Replace src/feature_extraction.py "
                        "with the matching Version 3 (288-feature) file."
                    )
                feature_rows.append(features)
                metadata_rows.append({
                    "Beat #": len(metadata_rows) + 1,
                    "Time (s)": round(sample / fs, 3),
                    "Annotation": symbol,
                    "Actual Class": CLASS_MAPPING[symbol],
                })

        if progress_callback and (index % 25 == 0 or index == total - 1):
            progress_callback((index + 1) / total)

    if not feature_rows:
        return pd.DataFrame(columns=["Beat #", "Time (s)", "Annotation", "Actual Class", "AI Prediction", "Result"])

    X = np.vstack(feature_rows)
    predictions = model.predict(X)

    for row, prediction in zip(metadata_rows, predictions):
        prediction = str(prediction)
        row["AI Prediction"] = prediction
        row["Result"] = "Correct" if row["Actual Class"] == prediction else "Different"

    return pd.DataFrame(metadata_rows)


def plot_signal(signal, fs, start_sample, end_sample, annotations=None, title="ECG Signal"):
    times = np.arange(start_sample, end_sample) / fs
    fig, ax = plt.subplots(figsize=(13, 3.1))
    ax.plot(times, signal[start_sample:end_sample], linewidth=1.05, color="#55d9e8")
    if annotations:
        visible = [(s, sym) for s, sym in annotations if start_sample <= s < end_sample]
        if visible:
            xs = [s / fs for s, _ in visible]
            ys = [signal[s] for s, _ in visible]
            ax.scatter(xs, ys, color="#ff667d", s=24, zorder=3, label="Annotated beat")
            ax.legend(frameon=False)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold", color="#e8f4ff")
    ax.set_xlabel("Time (seconds)", color="#b8ccdc")
    ax.set_ylabel("Amplitude", color="#b8ccdc")
    ax.grid(alpha=0.28, linestyle="--")
    fig.tight_layout()
    return fig



def calculate_hrv_metrics(ann_samples, ann_symbols, fs):
    """Estimate interval-based metrics from annotated beat locations.

    These are descriptive signal metrics, not clinical interpretations.
    """
    beat_positions = np.asarray(
        [int(s) for s, sym in zip(ann_samples, ann_symbols) if sym in BEAT_SYMBOLS],
        dtype=int
    )
    if len(beat_positions) < 3:
        return {"mean_hr": np.nan, "sdnn": np.nan, "rmssd": np.nan, "rr": np.array([])}

    rr_ms = np.diff(beat_positions) / float(fs) * 1000.0
    # Exclude implausible intervals and annotation gaps from summary metrics.
    valid_rr = rr_ms[(rr_ms >= 300.0) & (rr_ms <= 2000.0)]
    if len(valid_rr) < 2:
        return {"mean_hr": np.nan, "sdnn": np.nan, "rmssd": np.nan, "rr": valid_rr}

    rr_seconds = valid_rr / 1000.0
    mean_hr = float(np.mean(60.0 / rr_seconds))
    sdnn = float(np.std(valid_rr, ddof=1))
    rmssd = float(np.sqrt(np.mean(np.diff(valid_rr) ** 2))) if len(valid_rr) > 1 else np.nan
    return {"mean_hr": mean_hr, "sdnn": sdnn, "rmssd": rmssd, "rr": valid_rr}


def plot_ecg_monitor(filtered, fs, start_sec, window_sec, results=None):
    """Plot filtered ECG with predicted beat classes over the selected window."""
    start = max(0, int(start_sec * fs))
    end = min(len(filtered), start + int(window_sec * fs))
    if end <= start:
        end = min(len(filtered), start + max(2, int(fs * 2)))

    t = np.arange(start, end) / fs
    fig, ax = plt.subplots(figsize=(14, 4.0))
    ax.plot(t, filtered[start:end], color="#55d9e8", linewidth=1.0, label="Filtered ECG")

    colors = {
        "Normal": "#27c7a5",
        "Supraventricular": "#f3b64e",
        "Ventricular": "#ff667d",
    }
    if results is not None and not results.empty:
        visible = results[
            (results["Time (s)"] >= start / fs) &
            (results["Time (s)"] < end / fs)
        ]
        for class_name, color in colors.items():
            subset = visible[visible["AI Prediction"] == class_name]
            if not subset.empty:
                sample_indices = np.clip(
                    np.rint(subset["Time (s)"].to_numpy() * fs).astype(int),
                    0, len(filtered) - 1
                )
                ax.scatter(
                    subset["Time (s)"], filtered[sample_indices],
                    s=30, color=color, edgecolors="#081421", linewidths=.5,
                    label=f"{class_name} prediction", zorder=4
                )

    ax.set_title("ECG monitor · predicted beat markers", loc="left", fontweight="bold")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=.25, linestyle="--")
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_approximate_pqrst(filtered, fs, ann_samples, ann_symbols, beat_index):
    """Show one annotation-centred beat with explicitly heuristic P/QRS/T windows."""
    supported = [
        int(s) for s, sym in zip(ann_samples, ann_symbols)
        if sym in CLASS_MAPPING
    ]
    if not supported:
        return None

    beat_index = int(np.clip(beat_index, 0, len(supported) - 1))
    r_peak = supported[beat_index]
    left = int(round(0.35 * fs))
    right = int(round(0.45 * fs))
    start, end = r_peak - left, r_peak + right
    if start < 0 or end > len(filtered):
        return None

    x = (np.arange(start, end) - r_peak) / fs
    y = filtered[start:end]
    fig, ax = plt.subplots(figsize=(11, 4.0))
    ax.plot(x, y, color="#61d7e7", linewidth=1.7, label="Filtered beat")
    ax.axvspan(-0.20, -0.10, color="#55b8e8", alpha=.18, label="P window (approx.)")
    ax.axvspan(-0.08, 0.08, color="#bd83ff", alpha=.22, label="QRS window (approx.)")
    ax.axvspan(0.12, 0.32, color="#ff7d8d", alpha=.16, label="T window (approx.)")
    ax.axvline(0, color="#ffffff", linestyle="--", linewidth=1, alpha=.8, label="Annotated R position")
    ax.set_title("Annotation-centred beat morphology", loc="left", fontweight="bold")
    ax.set_xlabel("Time relative to annotated R position (seconds)")
    ax.set_ylabel("Amplitude")
    ax.grid(alpha=.22, linestyle="--")
    ax.legend(loc="upper right", ncol=2, frameon=False, fontsize=8)
    fig.tight_layout()
    return fig


def plot_rr_intervals(ann_samples, ann_symbols, fs):
    positions = np.asarray(
        [int(s) for s, sym in zip(ann_samples, ann_symbols) if sym in BEAT_SYMBOLS],
        dtype=int
    )
    if len(positions) < 2:
        return None
    times = positions[1:] / fs
    rr = np.diff(positions) / fs * 1000.0
    valid = (rr >= 300) & (rr <= 2000)
    fig, ax = plt.subplots(figsize=(11, 3.0))
    ax.plot(times[valid], rr[valid], color="#b77cff", linewidth=1.1, marker="o", markersize=2.5)
    ax.set_title("RR interval trend", loc="left", fontweight="bold")
    ax.set_xlabel("Time (seconds)")
    ax.set_ylabel("RR interval (ms)")
    ax.grid(alpha=.24, linestyle="--")
    fig.tight_layout()
    return fig

# LOAD MODEL + DATASET
model_candidates = [
    MODEL_DIR / "ecg_model_v3.pkl",
    MODEL_DIR / "ecg_model_smote.pkl",
]
model_path = next((p for p in model_candidates if p.exists()), None)
bundle, model = None, None
model_error = None

if model_path:
    try:
        bundle = load_model_bundle(str(model_path))
        model = bundle["model"] if isinstance(bundle, dict) else bundle
    except Exception as exc:
        model_error = str(exc)

try:
    available_records = get_available_records()
except Exception as exc:
    available_records = []
    dataset_error = str(exc)
else:
    dataset_error = None


# SIDEBAR
with st.sidebar:
    st.markdown("## ❤️ CardioSense AI")
    st.caption("ECG Intelligence Platform")
    st.divider()
    page = st.radio(
        "NAVIGATION",
        ["Overview", "ECG Explorer", "AI Beat Analysis", "Model Evaluation"],
        label_visibility="visible",
    )
    st.divider()
    st.markdown("**PROJECT DATA**")
    st.write("Dataset: MIT-BIH Arrhythmia")
    st.write(f"Available records: {len(available_records)}")
    st.write("Sampling rate: 360 Hz")
    st.write("Model: SMOTE + Random Forest")
    st.divider()
    if model is not None:
        st.markdown('<span class="status-pill">● MODEL LOADED</span>', unsafe_allow_html=True)
    else:
        st.warning("Model not loaded")
    st.caption("Signals & Systems Advanced Project")



# HEADER
st.markdown("""
<div class="hero">
  <div class="eyebrow">● MIT-BIH SIGNAL LAB &nbsp; / &nbsp; AI-POWERED ECG ANALYSIS</div>
  <h1>CardioSense AI</h1>
  <p>Advanced ECG signal processing, heartbeat classification and model evaluation.</p>
</div>
""", unsafe_allow_html=True)

if dataset_error:
    st.error(f"Dataset error: {dataset_error}")
if model_error:
    st.error(f"Model loading error: {model_error}")



# OVERVIEW
if page == "Overview":
    st.markdown('<div class="section-title">System Overview</div>', unsafe_allow_html=True)

    if bundle is not None:
        acc = float(bundle.get("accuracy", 0))
        macro = float(bundle.get("macro_f1", 0))
        feature_count = int(bundle.get("feature_count", getattr(model, "n_features_in_", 0)))
        fs = int(bundle.get("sampling_rate", 360))
    else:
        acc, macro, feature_count, fs = 0, 0, 0, 360

    c1, c2, c3, c4 = st.columns(4)
    with c1: metric_card("HELD-OUT ACCURACY", f"{acc*100:.2f}%", "Subject-wise test evaluation")
    with c2: metric_card("MACRO F1-SCORE", f"{macro:.4f}", "Across 3 heartbeat classes")
    with c3: metric_card("FEATURES", str(feature_count), "Per heartbeat")
    with c4: metric_card("SAMPLING RATE", f"{fs} Hz", "MIT-BIH ECG signal")

    st.markdown("")
    left, right = st.columns([1.2, 0.8], gap="large")
    with left:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.markdown("### Analysis Pipeline")
        st.markdown("""
        **01 · Data acquisition**  
        Original MIT-BIH WFDB records (`.dat`, `.hea`, `.atr`)

        **02 · Digital signal processing**  
        Bandpass filtering (0.5–40 Hz) and 50 Hz notch filtering

        **03 · Beat feature extraction**  
        288 waveform and numerical features

        **04 · Machine learning**  
        SMOTE + Random Forest classification

        **05 · Evaluation**  
        Subject-wise held-out test set, classification report and confusion matrix
        """)
        st.markdown('</div>', unsafe_allow_html=True)
    with right:
        st.markdown('<div class="soft-card">', unsafe_allow_html=True)
        st.markdown("### Heartbeat Classes")
        st.markdown("""
        - 🟢 **Normal** — normal beat group
        - 🟠 **Supraventricular** — supraventricular ectopic beat group
        - 🔴 **Ventricular** — ventricular ectopic beat group
        """)
        st.markdown("---")
        st.markdown("### Dataset Snapshot")
        st.metric("Available MIT-BIH records", len(available_records))
        st.metric("Total extracted beats", "100,610")
        # st.markdown('</div>', unsafe_allow_html=True)

    # st.markdown("")
    # st.markdown(
    #     '<div class="warning-note">Research prototype only. This system is not clinically validated and must not be used to diagnose, treat, or make medical decisions.</div>',
    #     unsafe_allow_html=True,
    # )


# ECG EXPLORER
elif page == "ECG Explorer":
    st.markdown('<div class="section-title">MIT-BIH ECG Explorer</div>', unsafe_allow_html=True)
    st.caption("Select an original MIT-BIH record and inspect its raw, filtered and frequency-domain signals.")

    if not available_records:
        st.error("No MIT-BIH records found. Check that the .hea, .dat and .atr files are inside the data folder.")
    else:
        record_id = st.selectbox("MIT-BIH Record", available_records, key="explorer_record")
        try:
            raw, filtered, sampling_rate, ann_samples, ann_symbols = load_record_data(record_id)
            duration = len(raw) / sampling_rate

            a, b, c = st.columns(3)
            a.metric("Sampling Frequency", f"{sampling_rate} Hz")
            b.metric("Record Duration", f"{duration/60:.1f} min")
            c.metric("Annotations", f"{len(ann_samples):,}")

            window = st.select_slider("Visible signal window", options=[5, 10, 15, 20, 25, 30], value=10)
            max_start = max(0.0, duration - window)
            start_sec = st.slider("Window start (seconds)", 0.0, float(max_start), 0.0, 1.0)
            start = int(start_sec * sampling_rate)
            end = min(len(raw), start + int(window * sampling_rate))
            annotation_points = [
                (int(s), sym) for s, sym in zip(ann_samples, ann_symbols)
                if sym in CLASS_MAPPING
            ]

            st.markdown("#### Raw ECG waveform")
            fig = plot_signal(raw, sampling_rate, start, end, title="Raw ECG")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.markdown("#### Filtered ECG waveform")
            fig = plot_signal(filtered, sampling_rate, start, end, annotation_points, "Filtered ECG with annotated beats")
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.markdown("#### Frequency-domain analysis (FFT)")
            segment = filtered[start:end]
            spectrum = np.abs(np.fft.rfft(segment - np.mean(segment)))
            frequencies = np.fft.rfftfreq(len(segment), d=1/sampling_rate)
            fig, ax = plt.subplots(figsize=(13, 3))
            ax.plot(frequencies, spectrum, color="#b77cff", linewidth=1.15)
            ax.set_xlim(0, min(100, sampling_rate/2))
            ax.set_xlabel("Frequency (Hz)")
            ax.set_ylabel("Magnitude")
            ax.set_title("Single-sided amplitude spectrum", loc="left", fontweight="bold")
            ax.grid(alpha=0.28, linestyle="--")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            st.download_button(
                "Download filtered signal window (CSV)",
                data=pd.DataFrame({
                    "Time_seconds": np.arange(start, end)/sampling_rate,
                    "Raw_ECG": raw[start:end],
                    "Filtered_ECG": filtered[start:end],
                }).to_csv(index=False),
                file_name=f"record_{record_id}_signal_window.csv",
                mime="text/csv",
            )
        except Exception as exc:
            st.exception(exc)


# ---------------------------------------------------------
# AI BEAT ANALYSIS
# ---------------------------------------------------------
elif page == "AI Beat Analysis":
    st.markdown('<div class="section-title">AI Heartbeat Classification</div>', unsafe_allow_html=True)
    st.caption("Run the trained Random Forest model on beats annotated in a selected MIT-BIH record.")

    if model is None:
        st.error("Model not found. Train the model first using: python -m src.train_model")
    elif not available_records:
        st.error("No MIT-BIH records found.")
    else:
        record_id = st.selectbox("Select ECG record for AI analysis", available_records, key="ai_record")
        split_info = load_split_info()
        train_ids = set(map(str, (split_info or {}).get("train_record_ids", bundle.get("train_record_ids", []) if isinstance(bundle, dict) else [])))
        test_ids = set(map(str, (split_info or {}).get("test_record_ids", bundle.get("test_record_ids", []) if isinstance(bundle, dict) else [])))

        if str(record_id) in test_ids:
            st.success("This record belongs to the held-out test split.")
        elif str(record_id) in train_ids:
            st.warning("This record belongs to the training split. Its record-level agreement is an in-sample preview.")
        else:
            st.info("This record's train/test membership is not available in the saved split metadata.")

        if st.button("▶ Analyze ECG Record", type="primary", use_container_width=True):
            try:
                with st.spinner("Loading ECG and extracting heartbeat features..."):
                    _, filtered, sampling_rate, ann_samples, ann_symbols = load_record_data(record_id)
                    progress = st.progress(0, text="Preparing ECG beat analysis...")
                    results = analyze_record(
                        filtered, sampling_rate, ann_samples, ann_symbols, model,
                        progress_callback=lambda value: progress.progress(
                            min(1.0, max(0.0, value)),
                            text=f"Extracting beat features: {value * 100:.0f}%"
                        ),
                    )
                    progress.empty()
                    st.session_state["beat_results"] = results
                    st.session_state["beat_record"] = str(record_id)
            except Exception as exc:
                st.error("Analysis could not be completed.")
                st.exception(exc)

        if st.session_state.get("beat_record") == str(record_id) and "beat_results" in st.session_state:
            results = st.session_state["beat_results"]
            if results.empty:
                st.warning("No supported annotated beats were available for classification.")
            else:
                agreement = accuracy_score(results["Actual Class"], results["AI Prediction"])
                correct = int((results["Actual Class"] == results["AI Prediction"]).sum())

                # Load the already-cached record so all visualizations use the same MIT-BIH source.
                raw, filtered, sampling_rate, ann_samples, ann_symbols = load_record_data(record_id)
                hrv = calculate_hrv_metrics(ann_samples, ann_symbols, sampling_rate)

                st.markdown("### Live ECG intelligence")
                x1, x2, x3, x4 = st.columns(4)
                x1.metric("Analyzed Beats", f"{len(results):,}")
                x2.metric("Record Agreement", f"{agreement*100:.2f}%")
                x3.metric("Mean Heart Rate", f"{hrv['mean_hr']:.1f} BPM" if np.isfinite(hrv["mean_hr"]) else "N/A")
                x4.metric("RR Intervals", f"{len(hrv['rr']):,}")

                y1, y2 = st.columns(2)
                y1.metric("SDNN", f"{hrv['sdnn']:.1f} ms" if np.isfinite(hrv["sdnn"]) else "N/A",
                          help="Standard deviation of accepted annotated RR intervals.")
                y2.metric("RMSSD", f"{hrv['rmssd']:.1f} ms" if np.isfinite(hrv["rmssd"]) else "N/A",
                          help="Root mean square of successive differences of accepted annotated RR intervals.")

                st.markdown(
                    '<div class="warning-note">Record-level agreement is a preview for this selected record, not the model’s aggregate independent test accuracy. HR/HRV values are descriptive estimates from annotated beat intervals; they are not clinical measurements.</div>',
                    unsafe_allow_html=True,
                )

                tab_monitor, tab_morphology, tab_analytics, tab_predictions = st.tabs([
                    "ECG Monitor", "P-QRS-T View", "HRV & Analytics", "Beat Predictions"
                ])

                with tab_monitor:
                    st.markdown("#### ECG monitor with AI beat markers")
                    duration = len(filtered) / sampling_rate
                    monitor_window = st.select_slider(
                        "Monitor window length (seconds)",
                        options=[5, 8, 10, 15, 20],
                        value=10,
                        key=f"monitor_window_{record_id}",
                    )
                    max_start = max(0.0, duration - monitor_window)
                    if max_start <= 0:
                        monitor_start = 0.0
                        st.caption("Showing the available beginning of this record.")
                    else:
                        monitor_start = st.slider(
                            "Move through ECG record (seconds)",
                            min_value=0.0,
                            max_value=float(max_start),
                            value=0.0,
                            step=1.0,
                            key=f"monitor_start_{record_id}",
                        )
                    fig = plot_ecg_monitor(
                        filtered, sampling_rate, monitor_start, monitor_window, results
                    )
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                    st.markdown("#### Predicted heartbeat distribution")
                    counts = results["AI Prediction"].value_counts().reindex(CLASS_ORDER, fill_value=0)
                    fig, ax = plt.subplots(figsize=(9, 3.2))
                    bars = ax.bar(
                        counts.index, counts.values,
                        color=["#28c7a5", "#f3b64e", "#ff667d"], width=.58
                    )
                    ax.set_ylabel("Beat count")
                    ax.grid(axis="y", alpha=.22, linestyle="--")
                    ax.bar_label(bars, padding=3)
                    fig.tight_layout()
                    st.pyplot(fig, use_container_width=True)
                    plt.close(fig)

                with tab_morphology:
                    st.markdown("#### Approximate P-QRS-T morphology windows")
                    st.caption(
                        "The colored bands are fixed illustrative windows around the MIT-BIH annotated beat position. "
                        "They are not validated P-wave/QRS/T-wave delineation boundaries."
                    )
                    beat_index = st.slider(
                        "Choose annotated beat",
                        min_value=0,
                        max_value=max(0, len(results) - 1),
                        value=min(10, max(0, len(results) - 1)),
                        key=f"morph_beat_{record_id}",
                    )
                    # Results contain only supported class annotations, in the same annotation order.
                    fig = plot_approximate_pqrst(
                        filtered, sampling_rate, ann_samples, ann_symbols, beat_index
                    )
                    if fig is not None:
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    else:
                        st.info("The selected beat is too close to the record boundary for this view.")
                    st.info(
                        "P, QRS and T regions are approximate time windows for educational visualization. "
                        "For research-grade delineation, a dedicated wave-boundary algorithm and validation dataset are required."
                    )

                with tab_analytics:
                    st.markdown("#### RR interval and heart-rate variability")
                    fig = plot_rr_intervals(ann_samples, ann_symbols, sampling_rate)
                    if fig is not None:
                        st.pyplot(fig, use_container_width=True)
                        plt.close(fig)
                    else:
                        st.info("Not enough annotated beats to calculate RR intervals.")
                    if len(hrv["rr"]) > 0:
                        rr_table = pd.DataFrame({
                            "RR interval #": np.arange(1, len(hrv["rr"]) + 1),
                            "RR interval (ms)": np.round(hrv["rr"], 2),
                        })
                        st.dataframe(rr_table, use_container_width=True, hide_index=True)
                        st.download_button(
                            "Download RR interval data",
                            data=rr_table.to_csv(index=False),
                            file_name=f"cardiosense_record_{record_id}_rr_intervals.csv",
                            mime="text/csv",
                            key=f"rr_download_{record_id}",
                        )

                with tab_predictions:
                    st.markdown("#### Beat-by-beat AI predictions")
                    st.metric("Matching predictions", f"{correct:,} / {len(results):,}")
                    st.dataframe(results, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download beat predictions",
                        data=results.to_csv(index=False),
                        file_name=f"cardiosense_record_{record_id}_predictions.csv",
                        mime="text/csv",
                        key=f"pred_download_{record_id}",
                    )


# ---------------------------------------------------------
# MODEL EVALUATION
# ---------------------------------------------------------
elif page == "Model Evaluation":
    st.markdown('<div class="section-title">Model Performance Evaluation</div>', unsafe_allow_html=True)
    st.caption("Official metrics are calculated on the untouched subject-wise held-out test set.")

    predictions_path = OUTPUT_DIR / "test_predictions_smote.csv"
    split_info = load_split_info()

    if not predictions_path.exists():
        st.warning("Test prediction file not found. Run python -m src.train_model first.")
    else:
        test_df = pd.read_csv(predictions_path)
        if not {"Actual", "Predicted"}.issubset(test_df.columns):
            st.error("The saved prediction CSV must contain Actual and Predicted columns.")
        else:
            y_true = test_df["Actual"].astype(str)
            y_pred = test_df["Predicted"].astype(str)
            test_accuracy = accuracy_score(y_true, y_pred)
            report_dict = classification_report(
                y_true, y_pred, labels=CLASS_ORDER,
                output_dict=True, zero_division=0
            )
            macro_f1 = report_dict["macro avg"]["f1-score"]

            m1, m2, m3 = st.columns(3)
            m1.metric("Held-Out Accuracy", f"{test_accuracy*100:.2f}%")
            m2.metric("Macro F1-score", f"{macro_f1:.4f}")
            m3.metric("Test Beats", f"{len(test_df):,}")

            if split_info:
                st.markdown("#### Subject-wise data split")
                train_ids = split_info.get("train_record_ids", [])
                test_ids = split_info.get("test_record_ids", [])
                st.write(f"**Training records ({len(train_ids)}):** " + ", ".join(train_ids))
                st.write(f"**Held-out test records ({len(test_ids)}):** " + ", ".join(test_ids))
                st.success("Train/test split metadata found. Record IDs are saved.")
            elif "Record_ID" in test_df.columns:
                st.write("**Held-out test records:** " + ", ".join(sorted(test_df["Record_ID"].astype(str).unique())))
            else:
                st.warning("Split metadata is missing. Re-run the updated training script to save exact record membership.")

            st.markdown("#### Classification report")
            report_table = pd.DataFrame(report_dict).T
            st.dataframe(report_table.round(3), use_container_width=True)

            st.markdown("#### Confusion matrix")
            cm = confusion_matrix(y_true, y_pred, labels=CLASS_ORDER)
            fig, ax = plt.subplots(figsize=(8, 5))
            ConfusionMatrixDisplay(cm, display_labels=CLASS_ORDER).plot(
                ax=ax, cmap="Blues", values_format="d", xticks_rotation=15, colorbar=False
            )
            ax.set_title("Held-Out Test Set Confusion Matrix", fontweight="bold")
            fig.tight_layout()
            st.pyplot(fig, use_container_width=True)
            plt.close(fig)

            if "Record_ID" in test_df.columns:
                st.markdown("#### Test performance by record")
                by_record = []
                for rid, group in test_df.groupby("Record_ID"):
                    by_record.append({
                        "Record": str(rid),
                        "Beats": len(group),
                        "Accuracy": accuracy_score(group["Actual"], group["Predicted"]) * 100,
                    })
                record_scores = pd.DataFrame(by_record).sort_values("Record")
                st.dataframe(record_scores.round(2), use_container_width=True, hide_index=True)

    st.markdown("#### Historical model comparison")
    comparison = pd.DataFrame({
        "Model": ["Version 1", "Version 2", "Version 3"],
        "Features": [258, 258, 288],
        "Accuracy (%)": [86.62, 84.17, 83.39],
        "Macro F1": [0.4384, 0.5030, 0.5210],
        "Supraventricular F1": [0.02, 0.22, 0.27],
    })
    st.dataframe(comparison, use_container_width=True, hide_index=True)
    st.caption("Version 3 has the highest Macro F1 among these recorded versions, while Version 1 has the highest overall accuracy.")


# FOOTER
st.divider()
# st.caption(
#     "CardioSense AI · Signals & Systems Advanced Project · "
#     "MIT-BIH Arrhythmia Database"
# )

