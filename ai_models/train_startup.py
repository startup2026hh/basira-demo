"""
ai_models/train_startup.py

Trains and evaluates the Machine 2 start-up classifier (healthy / 1 broken bar / 2 broken bars /
damaged ring) on the 43 real AGH recordings:
    python ai_models/prepare_startup.py
    python ai_models/train_startup.py

Evaluation (small dataset, so be careful):
  * leave-one-recording-out over all 43 start-ups (headline number);
  * a fixed held-out set (about 30 %), used by the live replay: those start-ups were never seen
    by the deployed model.
IMPORTANT LIMIT: each class was recorded on a different physical motor, so the model may partly
recognise the motor and not only the fault.
"""

import json
import os
import sys

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import LeaveOneOut, StratifiedShuffleSplit, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.dirname(__file__))
from startup_model import CLASS_ORDER, fault_score, startup_features, status_from_score  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data", "processed", "startup_replay.npz")
MODEL_OUT = os.path.join(ROOT, "ai_models", "saved_models", "startup_model.pkl")
RESULTS_OUT = os.path.join(ROOT, "ai_models", "startup_results.json")


def load_recordings(path=DATA):
    d = np.load(path)
    parts = np.split(d["flat"], np.cumsum(d["lengths"])[:-1])
    return list(d["names"]), np.array(d["classes"]), np.array(d["volts"]), parts


def make_model():
    return make_pipeline(StandardScaler(), LogisticRegression(max_iter=5000, C=1.0))


def main():
    names, y, volts, sigs = load_recordings()
    X = np.array([startup_features(s) for s in sigs])
    print("start-ups:", len(y), {c: int((y == c).sum()) for c in CLASS_ORDER})

    pred = cross_val_predict(make_model(), X, y, cv=LeaveOneOut())
    loo_acc = float((pred == y).mean())
    cm = confusion_matrix(y, pred, labels=list(CLASS_ORDER))
    healthy_vs_faulty = float(((pred == "p0") == (y == "p0")).mean())
    print("Leave-one-out accuracy (4 classes):", round(loo_acc, 3),
          "| healthy vs faulty:", round(healthy_vs_faulty, 3))
    print("Confusion matrix (rows true, columns predicted; order p0 p1 p2 pi):\n", cm)

    # baselines that do not use the current waveform at all
    base_v = float((cross_val_predict(make_model(), volts.reshape(-1, 1), y, cv=LeaveOneOut()) == y).mean())
    base_len = float((cross_val_predict(make_model(), np.array([[len(s)] for s in sigs]), y,
                                        cv=LeaveOneOut()) == y).mean())
    print("Baselines (LOO): supply voltage only", round(base_v, 3), "| recording length only", round(base_len, 3))

    # the same two baselines for the healthy-vs-faulty decision, and the majority-class rate
    faulty = (y != "p0")
    lengths_s = np.array([[len(s) / 1150.748] for s in sigs])
    hf_len = float((cross_val_predict(make_model(), lengths_s, faulty, cv=LeaveOneOut()) == faulty).mean())
    hf_volt = float((cross_val_predict(make_model(), volts.reshape(-1, 1).astype(float), faulty,
                                       cv=LeaveOneOut()) == faulty).mean())
    hf_major = float(max(faulty.mean(), 1 - faulty.mean()))
    print("Healthy vs faulty baselines (LOO): length only", round(hf_len, 3), "| voltage only",
          round(hf_volt, 3), "| always the majority class", round(hf_major, 3))

    sss = StratifiedShuffleSplit(n_splits=1, test_size=0.3, random_state=7)
    tr, te = next(sss.split(X, y))
    model = make_model().fit(X[tr], y[tr])
    test_acc = float((model.predict(X[te]) == y[te]).mean())
    print("Held-out start-ups:", len(te), " accuracy:", round(test_acc, 3))

    # status level (what the platform shows): the fault score of startup_model.py and its thresholds
    expected_status = {"p0": "HEALTHY", "p1": "WARNING", "p2": "FAULT", "pi": "FAULT"}

    def statuses(probas, classes):
        return np.array([status_from_score(fault_score(dict(zip(classes, p)))) for p in probas])

    loo_proba = cross_val_predict(make_model(), X, y, cv=LeaveOneOut(), method="predict_proba")
    loo_status = statuses(loo_proba, list(make_model().fit(X, y).classes_))
    loo_status_by_class = {c: {k: int((loo_status[y == c] == k).sum()) for k in ("HEALTHY", "WARNING", "FAULT")}
                           for c in CLASS_ORDER}
    loo_hf_status = int(((loo_status != "HEALTHY") == (y != "p0")).sum())
    te_status = statuses(model.predict_proba(X[te]), list(model.classes_))
    te_exact = int(sum(te_status[k] == expected_status[y[te][k]] for k in range(len(te))))
    te_hf = int(((te_status != "HEALTHY") == (y[te] != "p0")).sum())
    print("Status level, leave-one-out:", loo_status_by_class, "| healthy vs faulty correct:", loo_hf_status)
    print("Status level, held-out:", te_exact, "of", len(te), "exact;", te_hf, "of", len(te), "healthy vs faulty")

    summary = {
        "n_recordings": int(len(y)), "per_class": {c: int((y == c).sum()) for c in CLASS_ORDER},
        "leave_one_out_accuracy": loo_acc, "healthy_vs_faulty_accuracy": healthy_vs_faulty,
        "confusion_matrix_rows_true_p0_p1_p2_pi": cm.tolist(),
        "baseline_voltage_only": base_v, "baseline_length_only": base_len,
        "baseline_healthy_vs_faulty": {"length_only": hf_len, "voltage_only": hf_volt,
                                       "majority_class": hf_major},
        "train_recordings": int(len(tr)), "test_recordings": int(len(te)), "heldout_accuracy": test_acc,
        "test_names": [names[i] for i in te],
        "status_level": {
            "leave_one_out_status_by_true_class": loo_status_by_class,
            "leave_one_out_healthy_vs_faulty_correct": loo_hf_status,
            "heldout_status_exact": te_exact, "heldout_healthy_vs_faulty_correct": te_hf,
            "expected_status": expected_status},
        "features": "relative power in 7 frequency bands (log10), start-up segment",
        "model": "standardised logistic regression",
        "limit": "each class comes from a different physical motor",
    }
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    with open(RESULTS_OUT, "w") as f:
        json.dump(summary, f, indent=1)
    print("Saved", MODEL_OUT, "and", RESULTS_OUT)


if __name__ == "__main__":
    main()
