"""
ai_models/hydraulic_model.py

Live health monitor of Machine 3 (hydraulic power unit, real data).

Input, once per second:  temperature 1..4 (degC), motor power (W), vibration (mm/s).
Output: cooler condition  HEALTHY (100 %) / reduced efficiency (20 %) / near total failure (3 %)
        -> a fault score (0..1) and the usual status HEALTHY / WARNING / FAULT.

The classifier works on the last WINDOW seconds. Its 8 features are the mean of the four
temperatures and the differences between the sensors (TS2-TS1, TS3-TS1, TS4-TS1, TS3-TS2).
The differences matter: the absolute temperature at a given cooler fault changes with the state
of the other components (valve, pump, accumulator), the temperature profile between the sensors
changes much less. Motor power and vibration are monitored and shown, but are not model inputs
(adding them lowered the accuracy on unseen component combinations).
"""

import os
from collections import deque

import joblib
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(ROOT, "ai_models", "saved_models", "hydraulic_model.pkl")
WINDOW = 10
CHANNELS = ("temperature", "temperature2", "temperature3", "temperature4", "power", "vibration_mms")
WARNING_THRESHOLD = 0.30
FAULT_THRESHOLD = 0.50
CLASS_NAMES = ("failure", "reduced", "healthy")      # cooler condition 3 %, 20 %, 100 %


def window_features(window):
    """window: array (seconds, 6) in the order of CHANNELS -> 8 features."""
    t = np.asarray(window, dtype=float)[:, :4].mean(axis=0)
    return np.concatenate([t, [t[1] - t[0], t[2] - t[0], t[3] - t[0], t[2] - t[1]]])


def fault_score(proba):
    """proba = [P(failure), P(reduced), P(healthy)] -> score in [0, 1].
    Reduced efficiency gives 0.4 (WARNING), near total failure gives 1.0 (FAULT)."""
    return float(proba[0] + 0.4 * proba[1])


def status_from_score(score):
    if score >= FAULT_THRESHOLD:
        return "FAULT"
    if score >= WARNING_THRESHOLD:
        return "WARNING"
    return "HEALTHY"


class HydraulicMonitor:
    trigger_sensor = "vibration_mms"   # last message of each second

    def __init__(self, model):
        self.model = model
        self.buffers = {name: deque(maxlen=WINDOW) for name in CHANNELS}

    @classmethod
    def load(cls, path=MODEL_PATH):
        return cls(joblib.load(path))

    def clone(self):
        return HydraulicMonitor(self.model)

    def add_reading(self, sensor, value):
        if sensor in self.buffers:
            self.buffers[sensor].append(float(value))

    def ready(self):
        return all(len(b) == WINDOW for b in self.buffers.values())

    def predict(self, _unused=None):
        """None while warming up (10 s), else a dict with the scores and the status."""
        if not self.ready():
            return None
        window = np.stack([self.buffers[c] for c in CHANNELS], axis=1)
        proba = self.model.predict_proba(window_features(window).reshape(1, -1))[0]
        classes = list(self.model.classes_)                    # e.g. [3, 20, 100]
        p = np.array([proba[classes.index(c)] for c in (3, 20, 100)])
        score = fault_score(p)
        return {"fused": score, "status": status_from_score(score),
                "details": {"P(cooler failure)": float(p[0]), "P(reduced cooling)": float(p[1]),
                            "P(cooler healthy)": float(p[2])}}
