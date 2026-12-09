"""
ai_models/preprocessing.py

Turns the 4 raw CWRU .mat signals into a labeled, windowed, normalized
dataset ready to train a model on.

Why "windows"? A neural network can't take a 120,000+ sample signal as a
single input. Instead we slice each signal into many small overlapping
chunks ("windows") of fixed size (e.g. 1024 samples). Each window becomes
one training example, labeled with which bearing condition it came from.

Run with:
    python ai_models/preprocessing.py
"""

import os
import numpy as np
import scipy.io
from sklearn.preprocessing import StandardScaler
import joblib

# ---- Configuration ----
RAW_DIR = os.path.join("data", "raw", "cwru")
PROCESSED_DIR = os.path.join("data", "processed")

WINDOW_SIZE = 1024   # samples per window (~85ms at 12kHz)
STEP_SIZE = 512       # overlap: half the window size, so windows overlap 50%

FILES = {
    "normal.mat": 0,             # label 0 = healthy
    "inner_race_fault.mat": 1,   # label 1 = inner race fault
    "ball_fault.mat": 2,         # label 2 = ball fault
    "outer_race_fault.mat": 3,   # label 3 = outer race fault
}
LABEL_NAMES = ["Normal", "Inner race fault", "Ball fault", "Outer race fault"]


def load_de_signal(mat_path: str) -> np.ndarray:
    """Loads a CWRU .mat file and returns its Drive-End (DE) vibration signal,
    whatever its exact internal variable name is (e.g. X097_DE_time)."""
    mat = scipy.io.loadmat(mat_path)
    de_key = [k for k in mat.keys() if k.endswith("_DE_time")]
    if not de_key:
        raise ValueError(f"No _DE_time key found in {mat_path}. Keys were: {list(mat.keys())}")
    return mat[de_key[0]].flatten()


def make_windows(signal: np.ndarray, window_size: int, step: int) -> np.ndarray:
    """Slices a 1D signal into overlapping fixed-size windows.
    Returns an array of shape (n_windows, window_size)."""
    windows = []
    for start in range(0, len(signal) - window_size + 1, step):
        windows.append(signal[start:start + window_size])
    return np.array(windows)


TEST_FRACTION = 0.2  # last 20% of each raw recording is held out for testing


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    train_windows, test_windows = [], []
    train_labels, test_labels = [], []

    print("Loading each signal, splitting it in time, THEN windowing each part...")
    print("(this avoids data leakage: no window can appear in both train and test)\n")

    for filename, label in FILES.items():
        path = os.path.join(RAW_DIR, filename)
        signal = load_de_signal(path)

        # Split the RAW signal in time first: first 80% -> train, last 20% -> test.
        split_point = int(len(signal) * (1 - TEST_FRACTION))
        train_signal = signal[:split_point]
        test_signal = signal[split_point:]

        # Only NOW do we window each part separately. Since train_signal and
        # test_signal don't overlap in time, none of their windows can either.
        train_w = make_windows(train_signal, WINDOW_SIZE, STEP_SIZE)
        test_w = make_windows(test_signal, WINDOW_SIZE, STEP_SIZE)

        train_windows.append(train_w)
        test_windows.append(test_w)
        train_labels.append(np.full(len(train_w), label))
        test_labels.append(np.full(len(test_w), label))

        print(f"  {LABEL_NAMES[label]:20s}: {len(signal):>7} samples -> "
              f"{len(train_w):>4} train windows, {len(test_w):>3} test windows")

    X_train = np.concatenate(train_windows, axis=0)
    X_test = np.concatenate(test_windows, axis=0)
    y_train = np.concatenate(train_labels, axis=0)
    y_test = np.concatenate(test_labels, axis=0)
    print(f"\nTotal: {X_train.shape[0]} train windows, {X_test.shape[0]} test windows "
          f"of {X_train.shape[1]} samples each")

    # ---- Normalize ----
    # IMPORTANT: fit the scaler on TRAIN data only, then apply it to test data.
    # Fitting on test data too would itself be a (smaller) form of leakage.
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    # ---- Save everything for the training script to use next ----
    np.save(os.path.join(PROCESSED_DIR, "X_train.npy"), X_train)
    np.save(os.path.join(PROCESSED_DIR, "X_test.npy"), X_test)
    np.save(os.path.join(PROCESSED_DIR, "y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "y_test.npy"), y_test)
    joblib.dump(scaler, os.path.join(PROCESSED_DIR, "scaler.pkl"))

    print(f"\nSaved to {PROCESSED_DIR}/: X_train.npy, X_test.npy, y_train.npy, y_test.npy, scaler.pkl")
    print("Preprocessing done — ready for model training.")


if __name__ == "__main__":
    main()
