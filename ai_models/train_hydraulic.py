"""
ai_models/train_hydraulic.py

Trains and evaluates the Machine 3 classifier (cooler condition) on the real hydraulic-rig data.
Run after prepare_hydraulic.py:
    python ai_models/train_hydraulic.py

Honest evaluation: the other three components (valve, pump, accumulator) are also degraded in
many cycles. Cycles are therefore grouped by the combination of the OTHER three conditions, and
every test group is a combination that was never seen during training.
Writes ai_models/saved_models/hydraulic_model.pkl and ai_models/hydraulic_results.json.
"""

import json
import os

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import GroupShuffleSplit, LeaveOneGroupOut
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, os.path.dirname(__file__))
from hydraulic_model import WINDOW, fault_score, status_from_score, window_features  # noqa: E402

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA = os.path.join(ROOT, "data", "processed", "hydraulic_replay.npz")
MODEL_OUT = os.path.join(ROOT, "ai_models", "saved_models", "hydraulic_model.pkl")
RESULTS_OUT = os.path.join(ROOT, "ai_models", "hydraulic_results.json")
SEED = 42


def cycle_windows(d, idx):
    """All non-overlapping WINDOW-second windows of the chosen cycles -> X, y (cooler %), cycle id."""
    X, y, cyc = [], [], []
    for i in idx:
        ch = np.concatenate([d["temps"][i], d["power"][i][:, None], d["vib"][i][:, None]], axis=1)
        for s in range(0, 60 - WINDOW + 1, WINDOW):
            X.append(window_features(ch[s:s + WINDOW]))
            y.append(d["labels"][i, 0])
            cyc.append(i)
    return np.array(X), np.array(y), np.array(cyc)


def main():
    d = np.load(DATA)
    labels = d["labels"]
    n = len(labels)
    combos = {}
    groups = np.array([combos.setdefault(tuple(r[1:4]), len(combos)) for r in labels])   # valve, pump, accumulator
    print("cycles", n, " distinct 'other-fault' combinations", len(set(groups)))

    # fixed held-out test combinations (also used by the live replay)
    gss = GroupShuffleSplit(n_splits=1, test_size=0.2, random_state=SEED)
    train_idx, test_idx = next(gss.split(np.zeros(n), labels[:, 0], groups))
    Xtr, ytr, _ = cycle_windows(d, train_idx)
    Xte, yte, cte = cycle_windows(d, test_idx)
    print("train windows", len(Xtr), " test windows", len(Xte),
          " test cycles", len(test_idx), " train cycles", len(train_idx))

    candidates = {
        "Logistic regression": make_pipeline(StandardScaler(), LogisticRegression(max_iter=3000)),
        "Random forest": RandomForestClassifier(n_estimators=200, random_state=SEED),
    }
    results = {}
    # Strict evaluation: leave-one-combination-out over ALL cycles (48 folds). Each fold holds out
    # every cycle of one combination of valve/pump/accumulator conditions.
    Xall, yall, call = cycle_windows(d, np.arange(n))
    gall = groups[call]
    for name, model in candidates.items():
        wrong = 0
        per_class_wrong = {100: 0, 20: 0, 3: 0}
        logo_cm = np.zeros((3, 3), dtype=int)           # rows true 100/20/3, columns predicted
        for a, b in LeaveOneGroupOut().split(Xall, yall, gall):
            model.fit(Xall[a], yall[a])
            pr = model.predict(Xall[b])
            wrong += int((pr != yall[b]).sum())
            logo_cm += confusion_matrix(yall[b], pr, labels=[100, 20, 3])
            for c in per_class_wrong:
                per_class_wrong[c] += int(((yall[b] == c) & (pr != c)).sum())
        model.fit(Xtr, ytr)
        pred = model.predict(Xte)
        results[name] = {"leave_one_combination_out_accuracy": 1 - wrong / len(yall),
                         "errors_by_true_class": per_class_wrong, "folds": int(len(set(gall))),
                         "leave_one_combination_out_confusion_rows_true_100_20_3": logo_cm.tolist(),
                         "windows_by_true_class": {str(c): int((yall == c).sum()) for c in (100, 20, 3)},
                         "fixed_test_accuracy": float(accuracy_score(yte, pred)),
                         "fixed_test_macro_f1": float(f1_score(yte, pred, average="macro"))}
        print(name, results[name])

    best_name = max(results, key=lambda k: results[k]["leave_one_combination_out_accuracy"])
    best = candidates[best_name]
    best.fit(Xtr, ytr)                    # final model: trained on the training combinations only
    classes = list(best.classes_)
    pred = best.predict(Xte)
    cm = confusion_matrix(yte, pred, labels=[100, 20, 3])
    print("Chosen:", best_name, "\nConfusion matrix (rows true 100/20/3, columns predicted):\n", cm)

    # status-level check: HEALTHY vs fault (WARNING or FAULT) on the test windows
    proba = best.predict_proba(Xte)
    scores = np.array([fault_score([p[classes.index(3)], p[classes.index(20)], p[classes.index(100)]])
                       for p in proba])
    status = np.array([status_from_score(s) for s in scores])
    expected = np.array([{100: "HEALTHY", 20: "WARNING", 3: "FAULT"}[c] for c in yte])
    status_acc = float((status == expected).mean())
    fault_true = yte < 100
    fault_pred = status != "HEALTHY"
    tp = int((fault_true & fault_pred).sum()); fp = int((~fault_true & fault_pred).sum())
    fn = int((fault_true & ~fault_pred).sum()); tn = int((~fault_true & ~fault_pred).sum())
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    summary = {
        "model": best_name, "window_seconds": WINDOW, "classes": "cooler 100 / 20 / 3 %",
        "train_cycles": int(len(train_idx)), "test_cycles": int(len(test_idx)),
        "train_windows": int(len(Xtr)), "test_windows": int(len(Xte)),
        "comparison": results,
        "confusion_matrix_rows_true_100_20_3": cm.tolist(),
        "status_accuracy": status_acc,
        "fault_vs_healthy": {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
                             "precision": prec, "recall": rec,
                             "f1": 2 * prec * rec / max(prec + rec, 1e-9)},
        "test_cycle_ids": [int(i) for i in test_idx],
    }
    print(json.dumps({k: v for k, v in summary.items() if k != "test_cycle_ids"}, indent=1))
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(best, MODEL_OUT)
    with open(RESULTS_OUT, "w") as f:
        json.dump(summary, f, indent=1)
    print("Saved", MODEL_OUT, "and", RESULTS_OUT)


if __name__ == "__main__":
    main()
