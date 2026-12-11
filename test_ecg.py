
import sys
from pathlib import Path


import matplotlib.pyplot as plt

sys.path.append(
    str(Path(__file__).resolve().parent / "src")
)

from data_loader import load_ecg
from preprocessing import preprocess_ecg
from peak_detection import detect_r_peaks, calculate_heart_rate


# Load record 100
signal, fs = load_ecg("100")

print("ECG loaded successfully!")
print("Sampling frequency:", fs)
print("Total samples:", len(signal))
print("Duration:", round(len(signal) / fs, 2), "seconds")

# Process signal
filtered = preprocess_ecg(signal, fs)

# Analyze first 10 seconds
samples = fs * 10

raw_segment = signal[:samples]
filtered_segment = filtered[:samples]

# Detect R-peaks
peaks = detect_r_peaks(filtered_segment, fs)

heart_rate = calculate_heart_rate(peaks, fs)

print("Detected R-peaks:", len(peaks))
print("Estimated average HR:", heart_rate)

# Plot signal
time = range(samples)

plt.figure(figsize=(14, 6))

plt.subplot(2, 1, 1)
plt.plot(time, raw_segment)
plt.title("Original ECG Signal")
plt.ylabel("Amplitude")

plt.subplot(2, 1, 2)
plt.plot(time, filtered_segment)
plt.scatter(
    peaks,
    filtered_segment[peaks],
    color="red",
    label="Detected R-peaks"
)
plt.title("Filtered ECG with R-Peak Detection")
plt.xlabel("Samples")
plt.ylabel("Amplitude")
plt.legend()

plt.tight_layout()

from pathlib import Path

OUTPUT_DIR = Path(__file__).resolve().parent / "outputs"

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

plt.savefig(
    OUTPUT_DIR / "ecg_test.png",
    dpi=150,
    bbox_inches="tight"
)

print("ECG graph saved successfully!")

plt.show()
