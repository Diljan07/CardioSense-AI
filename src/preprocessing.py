
import numpy as np
from scipy.signal import butter, sosfiltfilt, iirnotch, filtfilt

def preprocess_ecg(
    signal,
    fs,
    lowcut=0.5,
    highcut=40.0,
    notch_freq=50.0
):
    """Offline ECG filtering."""

    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1 or len(signal) < 100:
        raise ValueError("Invalid or too-short ECG signal.")

    if not np.all(np.isfinite(signal)):
        raise ValueError("ECG contains NaN or infinite values.")

    if highcut >= fs / 2:
        raise ValueError(
            "High cutoff must be below Nyquist frequency."
        )

    # Fourth-order Butterworth band-pass filter
    sos = butter(
        4,
        [lowcut, highcut],
        btype="bandpass",
        fs=fs,
        output="sos"
    )

    filtered = sosfiltfilt(sos, signal)

    # Apply notch only if its frequency is below Nyquist
    if notch_freq < fs / 2:
        b, a = iirnotch(
            notch_freq,
            Q=30,
            fs=fs
        )

        filtered = filtfilt(b, a, filtered)

    return filtered