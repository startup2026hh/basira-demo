"""
ai_models/check_pipeline.py

Offline check of the whole AI chain (no MQTT needed).
Simulates: healthy 150 s -> fault 180 s -> recovery 100 s, runs the real
models + fusion every second, and prints a summary per phase.

Run with:
    python ai_models\check_pipeline.py
"""

import os
import random
import sys

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
sys.path.append(os.path.join(ROOT, "edge"))

from ai_models.inference import HealthMonitor            # noqa: E402
from simulate_sensors import VibrationReplay, FAULT_FILES, sample_second  # noqa: E402

PHASES = [("healthy", 150, False), ("fault", 180, True), ("recovery", 100, False)]


def run(monitor, replay):
    results = {}
    t = 0
    fault_start = None
    for name, length, faulty in PHASES:
        rows = []
        first_fault = None
        for i in range(length):
            if faulty:
                fault_start = fault_start if fault_start is not None else t
                if i % 60 == 0:
                    replay.fault_name = FAULT_FILES[(i // 60) % len(FAULT_FILES)]
            fe = i if faulty else None
            s = sample_second(t, fe, replay)
            monitor.add_reading("temperature", s["temperature"])
            monitor.add_reading("current", s["current"])
            monitor.add_reading("tension", s["tension"])
            r = monitor.predict(s["vibration"])
            if r is not None:
                rows.append(r)
                if first_fault is None and r["status"] == "FAULT":
                    first_fault = i
            t += 1
        results[name] = (rows, first_fault, faulty)
    return results


def summarize(results):
    for name, (rows, first_fault, faulty) in results.items():
        print(f"\n=== Phase: {name} ({len(rows)} predictions) ===")
        if not rows:
            print("  (no predictions - warm-up)")
            continue
        for key in ("vibration", "thermal", "tension", "fused"):
            v = np.array([r[key] for r in rows])
            print(f"  {key:10s} mean {v.mean():.3f}  min {v.min():.3f}  max {v.max():.3f}")
        statuses = [r["status"] for r in rows]
        for st in ("HEALTHY", "WARNING", "FAULT"):
            print(f"  {st:8s}: {100 * statuses.count(st) / len(statuses):5.1f} %")
        if faulty:
            if first_fault is None:
                print("  first FAULT status: never reached")
            else:
                print(f"  first FAULT status: {first_fault} s after the fault began")


def main():
    random.seed(0)
    np.random.seed(0)
    print("Loading models...")
    monitor = HealthMonitor.load()
    replay = VibrationReplay()
    summarize(run(monitor, replay))
    print("\nPaste this whole output to Claude.")


if __name__ == "__main__":
    main()
