"""
ai_models/startup_model.py

Machine 2 = induction motor checked at every START-UP, using the real AGH recordings
(AGH University of Krakow, Zenodo 17048028: one phase current at 1150.748 Hz, 4 motors:
healthy / 1 broken rotor bar / 2 broken rotor bars / damaged end ring, supplied at reduced
voltages).

The motor current of one start-up is converted into 7 features: the share of the signal power
in 7 frequency bands (relative values, so the amplitude, which depends on the supply voltage
and the motor, does not matter). A logistic regression gives the probability of each class.
"""

import os

import joblib
import numpy as np
from scipy import signal

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(ROOT, "ai_models", "saved_models", "startup_model.pkl")
FS = 1150.748
BANDS = [(0, 20), (20, 40), (40, 60), (60, 80), (80, 120), (120, 200), (200, 400)]
CLASS_ORDER = ("p0", "p1", "p2", "pi")
CLASS_LABEL = {"p0": "healthy", "p1": "1 broken bar", "p2": "2 broken bars", "pi": "damaged ring"}
WARNING_THRESHOLD = 0.30
FAULT_THRESHOLD = 0.50
SCORE_WEIGHT = {"p0": 0.0, "p1": 0.4, "p2": 0.9, "pi": 1.0}


def clean_startup(x):
    """Removes the constant +-10 A padding that follows the start-up in many raw recordings."""
    x = np.asarray(x, dtype=float)
    bad = np.flatnonzero(np.abs(x) >= 9.9)
    return x[:bad[0]] if len(bad) else x


def startup_features(x):
    """Current of one start-up (A, sampled at FS) -> 7 features (log of the relative band powers)."""
    x = np.asarray(x, dtype=float)
    env = np.abs(signal.hilbert(x - np.mean(x)))
    win = min(51, (len(env) // 2) * 2 - 1)
    env = signal.savgol_filter(env, win, 2) if win >= 5 else env
    active = np.flatnonzero(env > 0.35 * env.max())
    a, b = (active[0], active[-1]) if len(active) else (0, len(x) - 1)
    seg = x[a:b + 1] if b - a > 200 else x
    f, p = signal.welch(seg, FS, nperseg=min(512, len(seg)))
    total = p[(f >= 0) & (f < 400)].sum() + 1e-12
    return np.array([np.log10(p[(f >= lo) & (f < hi)].sum() / total + 1e-9) for lo, hi in BANDS])


def fault_score(proba_by_class):
    return float(sum(SCORE_WEIGHT[c] * p for c, p in proba_by_class.items()))


def status_from_score(score):
    if score >= FAULT_THRESHOLD:
        return "FAULT"
    if score >= WARNING_THRESHOLD:
        return "WARNING"
    return "HEALTHY"


class StartupMonitor:
    trigger_sensor = "startup_current"        # the prediction runs when a start-up arrives

    def __init__(self, model):
        self.model = model

    @classmethod
    def load(cls, path=MODEL_PATH):
        return cls(joblib.load(path))

    def clone(self):
        return StartupMonitor(self.model)

    def add_reading(self, sensor, value):
        pass                                   # nothing to buffer: one start-up = one decision

    def predict(self, samples):
        if samples is None or len(samples) < 300:
            return None
        proba = self.model.predict_proba(startup_features(clean_startup(samples)).reshape(1, -1))[0]
        by_class = dict(zip(self.model.classes_, proba))
        score = fault_score({c: by_class.get(c, 0.0) for c in CLASS_ORDER})
        return {"fused": score, "status": status_from_score(score),
                "details": {f"P({CLASS_LABEL[c]})": float(by_class.get(c, 0.0)) for c in CLASS_ORDER}}
