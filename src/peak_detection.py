
import numpy as np
import neurokit2 as nk

def detect_r_peaks(signal, fs):
    """Detect R-peaks in an ECG signal."""

    cleaned = nk.ecg_clean(
        signal,
        sampling_rate=fs,
        method="neurokit"
    )

    peaks, info = nk.ecg_peaks(
        cleaned,
        sampling_rate=fs
    )

    r_peaks = np.asarray(
        info["ECG_R_Peaks"],
        dtype=int
    )

    return r_peaks

def calculate_heart_rate(r_peaks, fs):
    """Calculate average heart rate from RR intervals."""

    if len(r_peaks) < 2:
        return None

    rr_intervals = np.diff(r_peaks) / fs

    # Exclude implausible intervals from this summary estimate
    valid_rr = rr_intervals[
        (rr_intervals >= 0.3) &
        (rr_intervals <= 2.0)
    ]

    if len(valid_rr) == 0:
        return None

    heart_rate = 60 / np.mean(valid_rr)

    return round(float(heart_rate), 2)

def get_rr_intervals(r_peaks, fs):
    """Return RR intervals in seconds."""

    if len(r_peaks) < 2:
        return np.array([])

    return np.diff(r_peaks) / fs