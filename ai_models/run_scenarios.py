r"""
ai_models/run_scenarios.py

Failure-scenario tests (chapter 3.6 / results for chapter 4).

Each scenario = 50 s of healthy readings (warm-up, not scored) followed by
100 s in which some sensors behave faultily. The real models + fusion run
every second. A second counts as an ALARM when the status is WARNING or FAULT.
Every scenario is repeated REPS times with different random seeds.

Ground truth: healthy scenario = no fault; every other scenario = fault
present from the first scored second (so slow faults such as overheating
are penalised for the time they need to become visible - that is realistic).

Run with:
    python ai_models\run_scenarios.py
Results are also saved to reports\scenario_results.csv
"""

import csv
import os
import random
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
sys.path.append(os.path.join(ROOT, "edge"))

from ai_models.inference import HealthMonitor  # noqa: E402
from simulate_sensors import (VibrationReplay, FAULT_FILES, gen_temperature,  # noqa: E402
                              gen_current, gen_tension)

# name: (vibration faulty, thermal faulty, tension faulty)
SCENARIOS = {
    "healthy machine": (False, False, False),
    "bearing fault only": (True, False, False),
    "overheating only": (False, True, False),
    "voltage faults only": (False, False, True),
    "all three faulty": (True, True, True),
}
WARMUP = 50
LENGTH = 100
REPS = 3


def run_once(monitor, replay, flags, seed):
    """Returns a list of result dicts, one per scored second."""
    random.seed(seed)
    replay.fault_name = FAULT_FILES[seed % len(FAULT_FILES)]
    for buf in monitor.buffers.values():
        buf.clear()
    vib_f, therm_f, tens_f = flags
    out = []
    for i in range(WARMUP + LENGTH):
        scored = i >= WARMUP
        e = i - WARMUP if scored else None
        monitor.add_reading("temperature", gen_temperature(e if therm_f else None, i))
        monitor.add_reading("current", gen_current(e if therm_f else None))
        monitor.add_reading("tension", gen_tension(i, e if tens_f else None))
        window = replay.window(vib_f and scored)
        if scored:
            out.append(monitor.predict(window))
    return out


def evaluate(monitor, replay):
    rows = []                       # one summary row per scenario
    y_true, y_pred = [], []
    for name, flags in SCENARIOS.items():
        truth = int(any(flags))
        alarms, faults, fused, delays = [], [], [], []
        for rep in range(REPS):
            results = run_once(monitor, replay, flags, seed=rep + 1)
            a = [int(r["status"] != "HEALTHY") for r in results]
            alarms += a
            faults += [int(r["status"] == "FAULT") for r in results]
            fused += [r["fused"] for r in results]
            y_true += [truth] * len(a)
            y_pred += a
            if 1 in a:
                delays.append(a.index(1))
        rows.append({
            "scenario": name,
            "alarm_pct": 100 * np.mean(alarms),
            "fault_pct": 100 * np.mean(faults),
            "mean_fused": float(np.mean(fused)),
            "detected_runs": f"{len(delays)}/{REPS}",
            "mean_delay_s": (float(np.mean(delays)) if delays else None),
        })
    return rows, np.array(y_true), np.array(y_pred)


def overall_metrics(y_true, y_pred):
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    acc = (tp + tn) / max(1, len(y_true))
    prec = tp / (tp + fp) if tp + fp else 0.0
    rec = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
    return {"tp": tp, "tn": tn, "fp": fp, "fn": fn,
            "accuracy": acc, "precision": prec, "recall": rec, "f1": f1}


def main():
    print("Loading models...")
    monitor = HealthMonitor.load()
    replay = VibrationReplay()
    print(f"Running {len(SCENARIOS)} scenarios x {REPS} repetitions x {LENGTH} s "
          "(a few minutes)...\n")
    rows, y_true, y_pred = evaluate(monitor, replay)

    print(f"{'Scenario':22s} {'Alarm %':>8s} {'FAULT %':>8s} {'Mean fused':>11s} "
          f"{'Detected':>9s} {'Delay (s)':>10s}")
    print("-" * 74)
    for r in rows:
        delay = f"{r['mean_delay_s']:.1f}" if r["mean_delay_s"] is not None else "never"
        print(f"{r['scenario']:22s} {r['alarm_pct']:8.1f} {r['fault_pct']:8.1f} "
              f"{r['mean_fused']:11.3f} {r['detected_runs']:>9s} {delay:>10s}")

    m = overall_metrics(y_true, y_pred)
    print("\nOverall (alarm = WARNING or FAULT, all scenarios, per second):")
    print(f"  Accuracy {m['accuracy']:.3f} | Precision {m['precision']:.3f} | "
          f"Recall {m['recall']:.3f} | F1 {m['f1']:.3f}")
    print(f"  TP {m['tp']}  TN {m['tn']}  FP {m['fp']}  FN {m['fn']}")

    os.makedirs(os.path.join(ROOT, "reports"), exist_ok=True)
    path = os.path.join(ROOT, "reports", "scenario_results.csv")
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"\nSaved: {path}")
    print("Paste this whole output to Claude.")


if __name__ == "__main__":
    main()
