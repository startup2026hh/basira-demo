"""
ai_models/preprocessing_thermal.py

Generates a synthetic but realistic labeled dataset for the THERMAL model,
which combines 2 sensor readings per timestep: temperature + intensity
(current). This mirrors how a real overheating fault behaves: temperature
rises AND current draw becomes irregular at the same time — that's why
these two signals are combined into one "thermal/electrical" modality.

Each training example is a WINDOW of WINDOW_SIZE consecutive readings for
both sensors (shape: window_size x 2), labeled normal (0) or fault (1).
We generate many randomized windows so the model sees varied examples
instead of memorizing one single simulated run.

Run with:
    python ai_models/preprocessing_thermal.py
"""

import os
import numpy as np
from sklearn.preprocessing import StandardScaler
import joblib

PROCESSED_DIR = os.path.join("data", "processed")
WINDOW_SIZE = 50          # 50 consecutive readings per window (e.g. ~50 seconds at 1Hz)
N_SAMPLES_PER_CLASS = 1000  # how many windows to generate for each class
TEST_FRACTION = 0.2

rng = np.random.default_rng(seed=42)  # reproducible randomness


def generate_normal_window():
    """Healthy machine: stable temperature around 45°C, stable current around 10A.
    Noise is larger than before so normal windows sometimes drift close to the
    fault range — real sensors are noisy, not perfectly clean."""
    t = np.arange(WINDOW_SIZE)
    # RANDOM PHASE: live windows slide, so the slow wave can start anywhere in the window
    phase = rng.uniform(0, 2 * np.pi)
    temperature = 45 + 2 * np.sin(2 * np.pi * 0.02 * t + phase) + rng.normal(0, 0.8, WINDOW_SIZE)
    intensity = 10 + rng.normal(0, 0.6, WINDOW_SIZE)
    return np.stack([temperature, intensity], axis=1)  # shape (WINDOW_SIZE, 2)


UNDETECTABLE_FAULT_FRACTION = 0.25  # 25% of faults are genuinely incipient / undetectable


def generate_fault_window():
    """Faulty machine: gradual overheating trend + irregular current spikes.

    A fixed fraction of "fault" windows are generated with EXACTLY the same
    statistics as normal windows (see UNDETECTABLE_FAULT_FRACTION). These
    represent truly incipient faults with no detectable signature yet in
    this modality alone — a realistic limitation, and the actual
    motivation for combining modalities later (fusion). This guarantees
    some irreducible error, so accuracy can't trivially reach 100%."""
    t = np.arange(WINDOW_SIZE)

    if rng.random() < UNDETECTABLE_FAULT_FRACTION:
        # Statistically identical to a normal window — genuinely undetectable
        # from this signal alone. The label is still 1 (it IS a real fault),
        # but no classifier could reliably catch it from this data.
        phase = rng.uniform(0, 2 * np.pi)
        temperature = 45 + 2 * np.sin(2 * np.pi * 0.02 * t + phase) + rng.normal(0, 0.8, WINDOW_SIZE)
        intensity = 10 + rng.normal(0, 0.6, WINDOW_SIZE)
        return np.stack([temperature, intensity], axis=1)

    # Otherwise: a detectable fault, with severity still randomized.
    overheating_slope = rng.uniform(0.05, 0.35)
    phase = rng.uniform(0, 2 * np.pi)
    temperature = (45 + 2 * np.sin(2 * np.pi * 0.02 * t + phase)
                   + overheating_slope * t + rng.normal(0, 0.8, WINDOW_SIZE))

    intensity = 10 + rng.normal(0, 0.6, WINDOW_SIZE)
    n_spikes = rng.integers(1, 4)
    spike_positions = rng.choice(WINDOW_SIZE, size=n_spikes, replace=False)
    intensity[spike_positions] += rng.uniform(1.0, 3.0, n_spikes) * rng.choice([-1, 1], n_spikes)

    return np.stack([temperature, intensity], axis=1)


def main():
    os.makedirs(PROCESSED_DIR, exist_ok=True)

    print(f"Generating {N_SAMPLES_PER_CLASS} normal + {N_SAMPLES_PER_CLASS} fault windows...")
    normal_windows = np.array([generate_normal_window() for _ in range(N_SAMPLES_PER_CLASS)])
    fault_windows = np.array([generate_fault_window() for _ in range(N_SAMPLES_PER_CLASS)])

    X = np.concatenate([normal_windows, fault_windows], axis=0)   # (2000, 50, 2)
    y = np.concatenate([np.zeros(N_SAMPLES_PER_CLASS), np.ones(N_SAMPLES_PER_CLASS)])

    # Shuffle before splitting (generation order was normal-then-fault)
    shuffle_idx = rng.permutation(len(X))
    X, y = X[shuffle_idx], y[shuffle_idx]

    split_point = int(len(X) * (1 - TEST_FRACTION))
    X_train, X_test = X[:split_point], X[split_point:]
    y_train, y_test = y[:split_point], y[split_point:]
    print(f"Train: {len(X_train)} windows | Test: {len(X_test)} windows")

    # ---- Normalize ----
    # StandardScaler works on 2D data, so flatten (window, 2) -> (window*2,) temporarily.
    n_train, n_test = len(X_train), len(X_test)
    scaler = StandardScaler()
    X_train_flat = scaler.fit_transform(X_train.reshape(n_train, -1))
    X_test_flat = scaler.transform(X_test.reshape(n_test, -1))
    X_train = X_train_flat.reshape(n_train, WINDOW_SIZE, 2)
    X_test = X_test_flat.reshape(n_test, WINDOW_SIZE, 2)

    np.save(os.path.join(PROCESSED_DIR, "thermal_X_train.npy"), X_train)
    np.save(os.path.join(PROCESSED_DIR, "thermal_X_test.npy"), X_test)
    np.save(os.path.join(PROCESSED_DIR, "thermal_y_train.npy"), y_train)
    np.save(os.path.join(PROCESSED_DIR, "thermal_y_test.npy"), y_test)
    joblib.dump(scaler, os.path.join(PROCESSED_DIR, "thermal_scaler.pkl"))

    print(f"\nSaved to {PROCESSED_DIR}/: thermal_X_train.npy, thermal_X_test.npy, "
          f"thermal_y_train.npy, thermal_y_test.npy, thermal_scaler.pkl")
    print("Thermal preprocessing done.")


if __name__ == "__main__":
    main()
