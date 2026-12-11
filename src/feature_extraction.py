import numpy as np

PRE_SECONDS = 0.25
POST_SECONDS = 0.45


def safe_skewness(values):
    """Calculate skewness without requiring extra libraries."""

    values = np.asarray(values, dtype=float)
    std = np.std(values)

    if std < 1e-10:
        return 0.0

    normalized = (values - np.mean(values)) / std
    return float(np.mean(normalized ** 3))


def safe_kurtosis(values):
    """Calculate excess kurtosis."""

    values = np.asarray(values, dtype=float)
    std = np.std(values)

    if std < 1e-10:
        return 0.0

    normalized = (values - np.mean(values)) / std
    return float(np.mean(normalized ** 4) - 3.0)


def estimate_qrs_width(beat, fs, r_index):
    """
    Approximate QRS width around the annotated beat position.

    This is a signal-derived estimate, not a clinical QRS measurement.
    """

    radius = max(1, int(0.08 * fs))

    start = max(0, r_index - radius)
    end = min(len(beat), r_index + radius + 1)

    qrs_region = beat[start:end]

    if len(qrs_region) < 3:
        return 0.0

    baseline = np.median(qrs_region)
    centered = qrs_region - baseline

    amplitude = np.max(np.abs(centered))

    if amplitude < 1e-10:
        return 0.0

    threshold = 0.5 * amplitude
    peak_index = int(np.argmax(np.abs(centered)))

    # Find the contiguous region around the dominant peak.
    left = peak_index
    right = peak_index

    while left > 0 and abs(centered[left - 1]) >= threshold:
        left -= 1

    while (
        right < len(centered) - 1
        and abs(centered[right + 1]) >= threshold
    ):
        right += 1

    width_seconds = (right - left + 1) / fs

    return float(width_seconds)


def extract_beat_features(
    signal,
    beat_position,
    fs,
    previous_rr=None
):
    """
    Extract original waveform features and advanced
    ECG morphology/statistical features.
    """

    signal = np.asarray(signal, dtype=float)

    if signal.ndim != 1:
        return None

    if not np.all(np.isfinite(signal)):
        return None

    pre_samples = int(PRE_SECONDS * fs)
    post_samples = int(POST_SECONDS * fs)

    start = int(beat_position) - pre_samples
    end = int(beat_position) + post_samples

    if start < 0 or end > len(signal):
        return None

    beat = np.asarray(
        signal[start:end],
        dtype=float
    )

    expected_length = pre_samples + post_samples

    if len(beat) != expected_length:
        return None

    if not np.all(np.isfinite(beat)):
        return None

    # 1. ORIGINAL NUMERICAL FEATURES
    mean_value = np.mean(beat)
    std_value = np.std(beat)
    max_value = np.max(beat)
    min_value = np.min(beat)
    energy = np.mean(beat ** 2)

    if previous_rr is None:
        previous_rr = 0.0

    numerical_features = np.array([
        mean_value,
        std_value,
        max_value,
        min_value,
        energy,
        previous_rr
    ], dtype=float)

    # 2. SIGNAL NORMALIZATION
    baseline = np.median(beat)
    centered = beat - baseline

    amplitude = np.max(np.abs(centered))

    if amplitude > 1e-10:
        normalized = centered / amplitude
    else:
        normalized = np.zeros_like(centered)

    # 3. MORPHOLOGY FEATURES
    r_index = pre_samples

    r_amplitude = centered[r_index]

    absolute_peak = np.max(np.abs(centered))

    peak_position = (
        np.argmax(np.abs(centered)) - r_index
    ) / fs

    peak_to_peak = np.ptp(beat)

    qrs_width = estimate_qrs_width(
        beat,
        fs,
        r_index
    )

    # 4. SLOPE FEATURES
    first_derivative = np.diff(beat)

    if len(first_derivative) > 0:
        mean_slope = np.mean(first_derivative)
        max_slope = np.max(first_derivative)
        min_slope = np.min(first_derivative)
        slope_std = np.std(first_derivative)
        slope_energy = np.mean(first_derivative ** 2)
    else:
        mean_slope = 0.0
        max_slope = 0.0
        min_slope = 0.0
        slope_std = 0.0
        slope_energy = 0.0


    # 5. STATISTICAL FEATURES
    median_value = np.median(beat)

    q25 = np.percentile(beat, 25)
    q75 = np.percentile(beat, 75)

    skewness = safe_skewness(beat)
    kurtosis = safe_kurtosis(beat)

    zero_crossings = np.sum(
        np.diff(np.signbit(centered)) != 0
    )

    # 6. SEGMENT-WISE FEATURES

    segment_features = []

    segments = np.array_split(beat, 3)

    for segment in segments:

        segment_features.extend([
            np.mean(segment),
            np.std(segment),
            np.mean(segment ** 2)
        ])

    # 7. QRS-REGION ENERGY

    qrs_radius = max(1, int(0.08 * fs))

    qrs_start = max(0, r_index - qrs_radius)
    qrs_end = min(len(beat), r_index + qrs_radius + 1)

    qrs_region = centered[qrs_start:qrs_end]

    qrs_energy = np.mean(qrs_region ** 2)

    total_energy = np.sum(centered ** 2) + 1e-10

    qrs_energy_ratio = (
        np.sum(qrs_region ** 2) / total_energy
    )

    # 8. ADVANCED FEATURE ARRAY
    advanced_features = np.array([

        # Amplitude and morphology
        r_amplitude,
        absolute_peak,
        peak_to_peak,
        peak_position,
        qrs_width,

        # Slope
        mean_slope,
        max_slope,
        min_slope,
        slope_std,
        slope_energy,

        # Statistics
        median_value,
        q25,
        q75,
        skewness,
        kurtosis,
        zero_crossings,

        # QRS energy
        qrs_energy,
        qrs_energy_ratio,

        # Normalized waveform statistics
        np.mean(normalized),
        np.std(normalized),

        # Previous RR information
        previous_rr
    ] + segment_features, dtype=float)


    # 9. COMBINE ALL FEATURES
    final_features = np.concatenate([
        beat,
        numerical_features,
        advanced_features
    ])

    if not np.all(np.isfinite(final_features)):
        return None

    return final_features


def extract_features_for_peaks(signal, peaks, fs):
    """Extract features for detected R-peaks."""

    features = []

    for i, peak in enumerate(peaks):

        previous_rr = None

        if i > 0:
            previous_rr = (
                peaks[i] - peaks[i - 1]
            ) / fs

        result = extract_beat_features(
            signal,
            int(peak),
            fs,
            previous_rr
        )

        if result is not None:
            features.append(result)

    if not features:
        return np.empty((0, 0))

    return np.asarray(features, dtype=float)
