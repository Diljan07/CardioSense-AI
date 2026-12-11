
# from pathlib import Path
# import wfdb

# # Project root directory
# BASE_DIR = Path(__file__).resolve().parent.parent
# DATA_DIR = (
#     BASE_DIR
#     / "data"
#     / "mit-bih-arrhythmia-database-1.0.0"
#     / "mitdbdir"
# )


# def get_available_records():
#     """Return locally available MIT-BIH record IDs."""
#     if not DATA_DIR.exists():
#         raise FileNotFoundError(
#             f"Dataset folder not found: {DATA_DIR}"
#         )

#     return sorted(
#         file.stem
#         for file in DATA_DIR.glob("*.hea")
#     )


# def load_ecg(record_id):
#     """Load ECG signal and sampling frequency."""
#     record_path = DATA_DIR / str(record_id)

#     if not Path(str(record_path) + ".hea").exists():
#         raise FileNotFoundError(
#             f"Record {record_id} not found in {DATA_DIR}"
#         )

#     record = wfdb.rdrecord(str(record_path))

#     # Use first ECG channel
#     signal = record.p_signal[:, 0]

#     fs = record.fs

#     return signal, fs


# def load_annotations(record_id):
#     """Load expert heartbeat annotations."""
#     record_path = DATA_DIR / str(record_id)

#     annotation = wfdb.rdann(
#         str(record_path),
#         "atr"
#     )

#     return annotation.sample, annotation.symbol










from pathlib import Path
import wfdb

# Main project directory
BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset root directory
DATA_ROOT = BASE_DIR / "data"


def find_record(record_id):
    """
    Automatically find an ECG record
    anywhere inside the data folder.
    """

    header_files = list(
        DATA_ROOT.rglob(f"{record_id}.hea")
    )

    if not header_files:
        raise FileNotFoundError(
            f"{record_id}.hea not found inside {DATA_ROOT}"
        )

    # Use the folder containing the header file
    header_path = header_files[0]

    record_path = header_path.with_suffix("")

    if not record_path.with_suffix(".dat").exists():
        raise FileNotFoundError(
            f"{record_id}.dat not found in {header_path.parent}"
        )

    return record_path



def get_available_records():
    """Return only the original MIT-BIH records."""

    original_records = [
        "100", "101", "102", "103", "104",
        "105", "106", "107", "108", "109",
        "111", "112", "113", "114", "115",
        "116", "117", "118", "119", "121",
        "122", "123", "124", "200", "201",
        "202", "203", "205", "207", "208",
        "209", "210", "212", "213", "214",
        "215", "217", "219", "220", "221",
        "222", "223", "228", "230", "231",
        "232", "233", "234"
    ]

    available = set(
        path.stem
        for path in DATA_ROOT.rglob("*.hea")
    )

    return [
        record
        for record in original_records
        if record in available
    ]



def load_ecg(record_id):
    """Load ECG waveform."""

    record_path = find_record(record_id)

    record = wfdb.rdrecord(str(record_path))

    signal = record.p_signal[:, 0]

    fs = record.fs

    return signal, fs


def load_annotations(record_id):
    """Load ECG heartbeat annotations."""

    record_path = find_record(record_id)

    annotation = wfdb.rdann(
        str(record_path),
        "atr"
    )

    return annotation.sample, annotation.symbol
