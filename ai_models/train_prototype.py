"""
ai_models/train_prototype.py

Trains and evaluates the Machine 4 (lab prototype) model from the CSV files written by
edge/record_prototype.py (folder data/prototype):
    python ai_models/train_prototype.py

One CSV file = one recording SESSION (motor started, 120 s recorded). The headline numbers come from
leave-one-session-out: each session is left out in turn, the model is trained on all the others and
tested on the left-out session. (A random split of windows would be misleading: windows of the same
session are almost identical.)

Files without the vibration band columns (the first recordings, made with the older firmware) are skipped.
IMPORTANT LIMITS: faults are staged by hand (2 coins taped on the motor, loosened fixing, cloth pressed on
the shaft); only 2 sessions per fault type, 4 for normal, all recorded on the same day with the same motor;
the normal level changes from one session to the next, so the numbers are preliminary.
"""

import csv
import glob
import json
import os
import sys

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier

sys.path.insert(0, os.path.dirname(__file__))
from prototype_model import (CLASS_ORDER, GROUP_OF_LABEL, NEEDED, PrototypeMonitor,  # noqa: E402
                             is_glitch, window_features)

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
DATA_DIR = os.path.join(ROOT, "data", "prototype")
MODEL_OUT = os.path.join(ROOT, "ai_models", "saved_models", "prototype_model.pkl")
RESULTS_OUT = os.path.join(ROOT, "ai_models", "prototype_results.json")
EXPECTED_STATUS_OK = {"normal": ("HEALTHY",), "mechanical": ("WARNING", "FAULT"), "overload": ("WARNING", "FAULT")}


def make_model():
    return RandomForestClassifier(n_estimators=300, min_samples_leaf=3, random_state=0)


def load_sessions(folder=DATA_DIR):
    """-> list of dicts {name, label, group, rows}; rows = list of dicts of floats (all windows of the file)."""
    sessions = []
    for path in sorted(glob.glob(os.path.join(folder, "*.csv"))):
        with open(path, newline="") as f:
            reader = csv.DictReader(f)
            cols = reader.fieldnames or []
            if "vibration_low" not in cols or "vibration_mid" not in cols or "label" not in cols:
                print("skipped (old format):", os.path.basename(path))
                continue
            rows = []
            label = None
            for r in reader:
                label = r["label"]
                rows.append({k: float(r[k]) for k in cols if k not in ("time", "label")})
        if label not in GROUP_OF_LABEL or not rows:
            print("skipped (unknown label):", os.path.basename(path))
            continue
        sessions.append({"name": os.path.basename(path), "label": label,
                         "group": GROUP_OF_LABEL[label], "rows": rows})
    return sessions


def usable(rows):
    return [r for r in rows if not is_glitch(r["vibration_peak"])]


def to_xy(sessions):
    X, y = [], []
    for s in sessions:
        for r in usable(s["rows"]):
            X.append(window_features(r["vibration_low"], r["vibration_mid"]))
            y.append(s["group"])
    return np.array(X), np.array(y)


def status_run(model, rows):
    """Feeds the windows of one session through the live monitor and returns the statuses it would show."""
    monitor = PrototypeMonitor(model)
    out = []
    for r in rows:
        for k in NEEDED:
            monitor.add_reading(k, r[k])
        res = monitor.predict()
        if res is not None:
            out.append(res["status"])
    return out


def main():
    sessions = load_sessions()
    groups = [s["group"] for s in sessions]
    print("sessions:", len(sessions), {g: groups.count(g) for g in CLASS_ORDER})
    if len(set(groups)) < 3:
        print("Need at least one session of each: normal, mechanical (unbalance/looseness) and overload.")
        sys.exit(1)

    per_session = []
    correct = {g: 0 for g in CLASS_ORDER}
    total = {g: 0 for g in CLASS_ORDER}
    hf_correct = hf_total = 0
    st_ok = {g: 0 for g in CLASS_ORDER}
    st_total = {g: 0 for g in CLASS_ORDER}
    st_counts = {g: {"HEALTHY": 0, "WARNING": 0, "FAULT": 0} for g in CLASS_ORDER}
    confusion = {g: {h: 0 for h in CLASS_ORDER} for g in CLASS_ORDER}
    for i, s in enumerate(sessions):
        train = [t for j, t in enumerate(sessions) if j != i]
        X, y = to_xy(train)
        model = make_model().fit(X, y)
        Xt, yt = to_xy([s])
        pred = model.predict(Xt)
        g = s["group"]
        acc = float(np.mean(pred == g))
        for p in pred:
            confusion[g][p] += 1
        correct[g] += int(np.sum(pred == g))
        total[g] += len(pred)
        hf_correct += int(np.sum((pred == "normal") == (g == "normal")))
        hf_total += len(pred)
        statuses = status_run(model, s["rows"])
        for st in statuses:
            st_counts[g][st] += 1
        st_ok[g] += sum(st in EXPECTED_STATUS_OK[g] for st in statuses)
        st_total[g] += len(statuses)
        per_session.append({"session": s["name"], "label": s["label"], "group": g, "windows": int(len(pred)),
                            "accuracy_when_left_out": acc,
                            "status_ok_when_left_out": (sum(st in EXPECTED_STATUS_OK[g] for st in statuses)
                                                        / max(len(statuses), 1))})
        print(f"  left out {s['name']:38s} {s['label']:10s} window accuracy {acc:5.2f}   "
              f"status ok {per_session[-1]['status_ok_when_left_out']:5.2f}")

    n_all = sum(total.values())
    recall = {g: correct[g] / total[g] for g in CLASS_ORDER}
    overall = sum(correct.values()) / n_all
    st_recall = {g: st_ok[g] / max(st_total[g], 1) for g in CLASS_ORDER}
    faulty_ok = sum(st_ok[g] for g in ("mechanical", "overload")) / (st_total["mechanical"] + st_total["overload"])
    print("\nLeave-one-session-out, model level (3 classes): accuracy", round(overall, 3),
          "| recall", {g: round(v, 3) for g, v in recall.items()})
    print("Healthy vs faulty (model level):", round(hf_correct / hf_total, 3))
    print("Status level (what the platform shows: probabilities smoothed over 3 windows, a status change held for 3 windows):")
    print("   normal shown HEALTHY:", round(st_recall["normal"], 3),
          "| mechanical shown WARNING/FAULT:", round(st_recall["mechanical"], 3),
          "| overload shown WARNING/FAULT:", round(st_recall["overload"], 3),
          "| any fault shown WARNING/FAULT:", round(faulty_ok, 3))
    print("Confusion (rows true, columns predicted):", [CLASS_ORDER, [[confusion[g][h] for h in CLASS_ORDER] for g in CLASS_ORDER]])

    X, y = to_xy(sessions)
    model = make_model().fit(X, y)
    summary = {
        "n_sessions": len(sessions), "sessions_per_group": {g: groups.count(g) for g in CLASS_ORDER},
        "windows_per_group_after_glitch_filter": {g: int(np.sum(y == g)) for g in CLASS_ORDER},
        "validation": "leave-one-session-out (each session left out in turn)",
        "model_level": {"accuracy": overall, "recall_by_group": recall,
                        "healthy_vs_faulty_accuracy": hf_correct / hf_total,
                        "confusion_rows_true_cols_pred_order_normal_mechanical_overload":
                            [[confusion[g][h] for h in CLASS_ORDER] for g in CLASS_ORDER]},
        "status_level": {"normal_shown_healthy": st_recall["normal"],
                         "mechanical_shown_warning_or_fault": st_recall["mechanical"],
                         "overload_shown_warning_or_fault": st_recall["overload"],
                         "any_fault_shown_warning_or_fault": faulty_ok,
                         "status_counts_by_true_group": st_counts},
        "per_session": per_session,
        "features": "log10 of the low (<9 Hz) and mid (9-40 Hz) vibration band RMS (g), 1.5 s windows",
        "status_rule": "probabilities averaged over 3 windows; a new status is shown after 3 windows in a row; starts HEALTHY",
        "model": "random forest, 300 trees, min_samples_leaf 3",
        "glitch_filter": "windows with peak >= 1.95 g are dropped",
        "limits": ["faults staged by hand", "2 sessions per fault type, 4 normal, one day, one motor",
                   "normal level changes between sessions (no baseline calibration yet)",
                   "unbalance and looseness are not separable: grouped as mechanical",
                   "current sensor not used (unreliable)"],
    }
    os.makedirs(os.path.dirname(MODEL_OUT), exist_ok=True)
    joblib.dump(model, MODEL_OUT)
    with open(RESULTS_OUT, "w") as f:
        json.dump(summary, f, indent=1)
    print("Saved", MODEL_OUT, "and", RESULTS_OUT)


if __name__ == "__main__":
    main()
