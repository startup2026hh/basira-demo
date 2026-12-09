"""
ai_models/preprocessing_tension.py

Generates a synthetic labeled dataset for the TENSION (voltage) model.
Each example is a window of WINDOW_SIZE consecutive voltage readings
(RMS volts, 1 reading per second), labeled normal (0) or fault (1).

Realistic ambiguity is built in from the start:
  - 25% of faults are "undetectable": statistically identical to normal
    (incipient faults with no visible voltage signature yet).
  - 10% of NORMAL windows contain a small harmless blip, so a few healthy
    windows look slightly suspicious (this causes some false alarms).

Detectable fault types: voltage sag, voltage swell, unstable supply.

Run with:
    python ai_models/preprocessing_tension.py
"""

import os
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

PROCESSED_DIR = os.path.join("data", "processed")
WINDOW_SIZE = 50
N_SAMPLES_PER_CLASS = 1000
TEST_FRACTION = 0.2
UNDETECTABLE_FAULT_FRACTION = 0.25
HARMLESS_BLIP_FRACTION = 0.10
NOMINAL_VOLTAGE = 230.0

rng = np.random.default_rng(seed=7)


def base_signal():
    t = np.arange(WINDOW_SIZE)
    phase = rng.uniform(0, 2 * np.pi)   # live windows slide, so the phase is arbitrary
    return NOMINAL_VOLTAGE + 1.0 * np.sin(2 * np.pi * 0.03 * t + phase) + rng.normal(0, 2.0, WINDOW_SIZE)


def generate_normal_window():
    v = base_signal()
    if rng.random() < HARMLESS_BLIP_FRACTION:
        start = rng.integers(0, WINDOW_SIZE - 5)
        v[start:start + 5] += rng.uniform(3, 6) * rng.choice([-1, 1])
    return v.reshape(WINDOW_SIZE, 1)


def generate_fault_window():
    if rng.random() < UNDETECTABLE_FAULT_FRACTION:
        return base_signal().reshape(WINDOW_SIZE, 1)  # identical to normal statistically

    v = base_signal()
    fault_type = rng.choice(["sag", "swell", "unstable"])
    if fault_type in ("sag", "swell"):
        length = rng.integers(8, 21)
        start = rng.integers(0, WINDOW_SIZE - length)
        magnitude = rng.uniform(8, 25) * (-1 if fault_type == "sag" else 1)
        v[start:start + length] += magnitude
    else:  # unstable supply: much higher variance across the whole window
        v += rng.normal(0, rng.uniform(5, 9), WINDOW_SIZE)
    return v.reshape(WINDOW_SIZE, 1)


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print(f"Generating {N_SAMPLES_PER_CLASS} normal + {N_SAMPLES_PER_CLASS} fault windows...")
    normal = np.array([generate_normal_window() for _ in range(N_SAMPLES_PER_CLASS)])
    fault = np.array([generate_fault_window() for _ in range(N_SAMPLES_PER_CLASS)])

    X = np.concatenate([normal, fault], axis=0)  # (2000, 50, 1)
    y = np.concatenate([np.zeros(N_SAMPLES_PER_CLASS), np.ones(N_SAMPLES_PER_CLASS)])

    idx = rng.permutation(len(X))
    X, y = X[idx], y[idx]

    split = int(len(X) * (1 - TEST_FRACTION))
    X_train, X_test = X[:split], X[split:]
    y_train, y_test = y[:split], y[split:]
    print(f"Train: {len(X_train)} windows | Test: {len(X_test)} windows")

    # Fit scaler on TRAIN only, then apply to test (avoids leakage)
    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train.reshape(len(X_train), -1)).reshape(-1, WINDOW_SIZE, 1)
    X_test = scaler.transform(X_test.reshape(len(X_test), -1)).reshape(-1, WINDOW_SIZE, 1)

    np.save(os.path.join(PROCESSED_DIR, "tension_X_train.npy"), X_train)
    np.save(os.path.join(PROCESSED_DIR, "tension_X_test.npy"), X_test)
    np.save(os.path.join(PROCESSED_DIR, "tension_y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "tension_y_test.npy"), y_test)
    joblib.dump(scaler, os.path.join(PROCESSED_DIR, "tension_scaler.pkl"))

    print(f"\nSaved to {PROCESSED_DIR}/: tension_X_train.npy, tension_X_test.npy, "
          f"tension_y_train.npy, tension_y_test.npy, tension_scaler.pkl")
    print("Tension preprocessing done.")


if __name__ == "__main__":
    main()
