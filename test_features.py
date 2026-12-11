
from src.data_loader import load_ecg
from src.preprocessing import preprocess_ecg
from src.feature_extraction import extract_beat_features
from src.data_loader import load_annotations

record_id = "100"

signal, fs = load_ecg(record_id)
filtered_signal = preprocess_ecg(signal, fs)

ann_samples, ann_symbols = load_annotations(record_id)

for sample, symbol in zip(ann_samples, ann_symbols):

    if symbol in ["N", "L", "R", "A", "a", "J", "S", "V", "E"]:

        features = extract_beat_features(
            filtered_signal,
            int(sample),
            fs,
            previous_rr=0.8
        )

        if features is not None:
            print("Feature count:", len(features))
            print("All features finite:", all(map(
                lambda x: __import__("math").isfinite(float(x)),
                features
            )))
            break
