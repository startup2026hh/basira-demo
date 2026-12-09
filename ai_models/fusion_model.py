"""
ai_models/fusion_model.py   (version 2 - handles single-sensor faults)

LATE FUSION of the three trained models (vibration, thermal, tension).

Each model outputs a "fault probability" for its own sensor group. A small
logistic-regression meta-model combines the 3 scores into ONE machine-level
fault probability.

WHY VERSION 2: the first version trained the meta-model on observations in
which all three sensors were always faulty together or healthy together. The
scenario tests (run_scenarios.py) showed the consequence: it learned
"vibration is enough" and ignored overheating-only or voltage-only faults.
Now every simulated observation draws a FAULT PATTERN: healthy, or any
non-empty subset of {vibration, thermal, tension} faulty. The machine is
faulty (label 1) as soon as ANY group is faulty.

IMPORTANT (limitation to state in the report): the three datasets come from
different sources, so there is no real moment where all three sensors were
recorded together. Observations are SIMULATED by pairing random held-out test
windows. Each modality's held-out windows are split in two halves (fusion
TRAIN half / fusion TEST half), so no window is shared.

Run with:
    python ai_models/fusion_model.py
"""

import itertools
import os

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

PROCESSED_DIR = os.path.join("data", "processed")
MODELS_DIR = os.path.join("ai_models", "saved_models")
N_FUSION_TRAIN = 4000
N_FUSION_TEST = 2000
MODALITIES = ["vibration", "thermal", "tension"]
P_HEALTHY = 0.4           # share of healthy observations; the rest is split over the 7 fault patterns
ALARM_THRESHOLDS = [0.15, 0.30]   # candidate WARNING lines (FAULT line is 0.5)
C_REG = 10.0              # weak regularisation so single-sensor faults get enough weight

# (vibration faulty, thermal faulty, tension faulty); index 0 = healthy
PATTERNS = [(0, 0, 0)] + [p for p in itertools.product([0, 1], repeat=3) if any(p)]
PATTERN_NAMES = ["healthy"] + [
    "+".join(n for n, f in zip(["vib", "thermal", "tension"], p) if f)
    for p in PATTERNS[1:]
]

rng = np.random.default_rng(seed=123)


def load_scores():
    """Runs each trained model on its held-out test windows.
    Returns {modality: (fault_scores, binary_labels)}."""
    from tensorflow import keras
    out = {}

    model = keras.models.load_model(os.path.join(MODELS_DIR, "vibration_model.keras"))
    X = np.load(os.path.join(PROCESSED_DIR, "X_test.npy")).reshape(-1, 1024, 1)
    y = np.load(os.path.join(PROCESSED_DIR, "y_test.npy"))
    probs = model.predict(X, verbose=0)
    out["vibration"] = (1.0 - probs[:, 0], (y > 0).astype(int))

    for name, fname in [("thermal", "thermal_model.keras"), ("tension", "tension_model.keras")]:
        model = keras.models.load_model(os.path.join(MODELS_DIR, fname))
        X = np.load(os.path.join(PROCESSED_DIR, f"{name}_X_test.npy"))
        y = np.load(os.path.join(PROCESSED_DIR, f"{name}_y_test.npy")).astype(int)
        out[name] = (model.predict(X, verbose=0).flatten(), y)
    return out


def split_pools(scores_and_labels):
    """pools[modality][half][class] = array of scores (halves never share a window)."""
    pools = {}
    for name, (scores, labels) in scores_and_labels.items():
        pools[name] = {0: {}, 1: {}}
        for c in (0, 1):
            idx = rng.permutation(np.where(labels == c)[0])
            half = len(idx) // 2
            pools[name][0][c] = scores[idx[:half]]
            pools[name][1][c] = scores[idx[half:]]
    return pools


def build_fusion_set(pools, half, n):
    """n simulated observations. Returns scores S (n x 3), machine label y
    (1 if ANY group is faulty) and the pattern index of each observation."""
    probs = np.array([P_HEALTHY] + [(1 - P_HEALTHY) / (len(PATTERNS) - 1)] * (len(PATTERNS) - 1))
    pat = rng.choice(len(PATTERNS), size=n, p=probs)
    S = np.zeros((n, len(MODALITIES)))
    for i, p in enumerate(pat):
        for j, name in enumerate(MODALITIES):
            S[i, j] = rng.choice(pools[name][half][PATTERNS[p][j]])
    y = (pat > 0).astype(int)
    return S, y, pat


def metrics(y_true, y_pred):
    return (accuracy_score(y_true, y_pred),
            precision_score(y_true, y_pred, zero_division=0),
            recall_score(y_true, y_pred, zero_division=0),
            f1_score(y_true, y_pred, zero_division=0))


def run(pools):
    """Trains the meta-model, prints the report, returns the meta-model."""
    S_train, y_train, pat_train = build_fusion_set(pools, 0, N_FUSION_TRAIN)
    S_test, y_test, pat_test = build_fusion_set(pools, 1, N_FUSION_TEST)
    print(f"Fusion train: {len(y_train)} simulated observations | Fusion test: {len(y_test)}\n")

    meta = LogisticRegression(C=C_REG, max_iter=1000).fit(S_train, y_train)
    p_meta = meta.predict_proba(S_test)[:, 1]

    results = {}
    for j, name in enumerate(MODALITIES):
        results[f"{name} alone"] = metrics(y_test, (S_test[:, j] > 0.5).astype(int))
    results["Average of 3 scores"] = metrics(y_test, (S_test.mean(axis=1) > 0.5).astype(int))
    results["OR rule (any model > 0.5)"] = metrics(y_test, (S_test > 0.5).any(axis=1).astype(int))
    results["Meta-model (all 3)"] = metrics(y_test, (p_meta > 0.5).astype(int))
    for th in ALARM_THRESHOLDS:
        results[f"Meta-model, alarm >= {th:.2f}"] = metrics(y_test, (p_meta >= th).astype(int))

    print(f"{'Method':30s} {'Acc':>6s} {'Prec':>6s} {'Recall':>7s} {'F1':>6s}")
    print("-" * 60)
    for name, (a, p, r, f) in results.items():
        print(f"{name:30s} {a:6.3f} {p:6.3f} {r:7.3f} {f:6.3f}")

    print("\nMeta-model weights (bigger = trusted more) and intercept:")
    for name, w in zip(MODALITIES, meta.coef_[0]):
        print(f"  {name:10s}: {w:6.2f}")
    print(f"  intercept : {meta.intercept_[0]:6.2f}")

    print("\nPer fault pattern - share of observations flagged by the meta-model:")
    head = f"{'Pattern':22s} {'n':>5s} {'FAULT>=0.5':>11s}"
    for th in ALARM_THRESHOLDS:
        head += f" {'alarm>=' + format(th, '.2f'):>11s}"
    print(head + f" {'vib alone':>10s}")
    for k, pname in enumerate(PATTERN_NAMES):
        m = pat_test == k
        if not m.any():
            continue
        row = f"{pname:22s} {m.sum():5d} {(p_meta[m] > 0.5).mean():11.3f}"
        for th in ALARM_THRESHOLDS:
            row += f" {(p_meta[m] >= th).mean():11.3f}"
        row += f" {(S_test[m, 0] > 0.5).mean():10.3f}"
        if k == 0:
            row += "   <- false alarm rate"
        print(row)

    print("\nConfusion matrix - meta-model, threshold 0.5 (rows = actual, cols = predicted):")
    print(confusion_matrix(y_test, (p_meta > 0.5).astype(int)))

    # Scenario: vibration sensor OFFLINE. Only thermal + tension are used; observations whose
    # ONLY fault is in the bearing are excluded (nothing is left that could see it).
    vib_only = PATTERNS.index((1, 0, 0))
    ktr, kte = pat_train != vib_only, pat_test != vib_only
    meta_off = LogisticRegression(C=C_REG, max_iter=1000).fit(S_train[ktr][:, 1:], y_train[ktr])
    p_off = meta_off.predict_proba(S_test[kte][:, 1:])[:, 1]
    a, pr, r, f = metrics(y_test[kte], (p_off > 0.5).astype(int))
    print("\nVibration sensor OFFLINE (thermal + tension only, bearing-only faults excluded):")
    print(f"  Acc {a:.3f} | Prec {pr:.3f} | Recall {r:.3f} | F1 {f:.3f}")
    return meta


def main():
    print("Running the 3 trained models on their held-out test windows...")
    pools = split_pools(load_scores())
    meta = run(pools)
    path = os.path.join(MODELS_DIR, "fusion_meta_model.pkl")
    joblib.dump(meta, path)
    print(f"\nSaved meta-model to {path}")


if __name__ == "__main__":
    main()
