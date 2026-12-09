"""
ai_models/prototype_model.py

Live health monitor of Machine 4 = OUR OWN lab prototype (ESP32 + MPU6050 + DHT22 + voltage sensor,
small 12 V geared DC motor). Unlike Machines 1-3 this machine is live, not a replay.

Input, about once per 1.7 s (one ESP32 cycle). The vibration values come from one 1.5 s window sampled at
1 kHz, gravity removed (see the firmware):
    vibration_low   RMS of the vibration below about 9 Hz (g)
    vibration_mid   RMS of the vibration 9-40 Hz (g)
    vibration_peak  largest instant value in the window (g): only used to reject sensor glitches
    tension         motor supply voltage (V): only used to pause the AI when the motor is off

Model: random forest on the log10 of the low and mid bands -> probability of 3 conditions
    normal / mechanical fault (staged unbalance or loose fixing) / overload (friction on the shaft).
Fault score = 0.6 x P(mechanical) + 1.0 x P(overload); the usual thresholds (0.30 WARNING, 0.50 FAULT)
turn it into the status. The probabilities are averaged over the last SMOOTH windows (about 5 s).
The weights 0.6 and 1.0 are a design choice, not a calibrated severity.
The status SHOWN (and therefore the alerts, which are raised when it changes) only changes after the new status
has come out of the score in HOLD windows in a row (about 5 s). This is a plain de-bouncing rule against
flickering between HEALTHY and WARNING; it costs about HOLD windows of delay and does not cure the drift of the
normal level between sessions (see train_prototype.py). It starts at HEALTHY.

Why only the two low bands: the total RMS cannot separate the conditions (it is dominated by the motor's
own high-frequency vibration, which also changes from one run to the next), and the high band was left
out because its normal level moved a lot between sessions.

Rules that run in the listener (not in this file): supply voltage, temperature and humidity limits.
The ACS712 current sensor is shown but NOT used (unreliable at this motor's current).
"""

import os
from collections import deque

import joblib
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODEL_PATH = os.path.join(ROOT, "ai_models", "saved_models", "prototype_model.pkl")
CLASS_ORDER = ("normal", "mechanical", "overload")
CLASS_LABEL = {"normal": "normal", "mechanical": "mechanical fault (unbalance / looseness)",
               "overload": "overload"}
GROUP_OF_LABEL = {"normal": "normal", "unbalance": "mechanical", "looseness": "mechanical",
                  "overload": "overload"}           # label written by record_prototype.py -> model class
SCORE_WEIGHT = {"normal": 0.0, "mechanical": 0.6, "overload": 1.0}
WARNING_THRESHOLD = 0.30
FAULT_THRESHOLD = 0.50
GLITCH_PEAK_G = 1.95        # a window whose peak reaches the sensor limit (about 2 g) is a read error: dropped
MIN_SUPPLY_V = 5.0          # below this the motor is not powered: no health decision
SMOOTH = 3                  # probabilities averaged over the last windows
HOLD = 3                    # a new status is shown only after this many windows in a row (about 5 s)
NEEDED = ("vibration_low", "vibration_mid", "vibration_peak", "tension")


def window_features(low, mid):
    """RMS of the low and mid bands (g) -> the 2 model features (log10)."""
    return np.array([np.log10(max(float(low), 1e-5)), np.log10(max(float(mid), 1e-5))])


def is_glitch(peak):
    return float(peak) >= GLITCH_PEAK_G


def fault_score(proba_by_class):
    return float(sum(SCORE_WEIGHT[c] * p for c, p in proba_by_class.items()))


def status_from_score(score):
    if score >= FAULT_THRESHOLD:
        return "FAULT"
    if score >= WARNING_THRESHOLD:
        return "WARNING"
    return "HEALTHY"


class PrototypeMonitor:
    trigger_sensor = "vibration_rms"       # the ESP32 publishes it LAST in each cycle

    def __init__(self, model):
        self.model = model
        self.latest = {}
        self.recent = deque(maxlen=SMOOTH)
        self.shown = "HEALTHY"             # status shown so far
        self.pending = None                # a different status that is waiting to be confirmed
        self.pending_count = 0

    @classmethod
    def load(cls, path=MODEL_PATH):
        return cls(joblib.load(path))

    def clone(self):
        return PrototypeMonitor(self.model)

    def add_reading(self, sensor, value):
        if sensor in NEEDED:
            self.latest[sensor] = float(value)

    def predict(self, _unused=None):
        """None while the data is incomplete, the motor is off or the window is a glitch;
        else a dict with the fault score, the status and the class probabilities."""
        if any(k not in self.latest for k in NEEDED):
            return None
        if self.latest["tension"] < MIN_SUPPLY_V:
            self.recent.clear()                      # motor stopped: start again when it runs
            self.shown, self.pending, self.pending_count = "HEALTHY", None, 0
            return None
        if is_glitch(self.latest["vibration_peak"]):
            return None
        x = window_features(self.latest["vibration_low"], self.latest["vibration_mid"]).reshape(1, -1)
        proba = self.model.predict_proba(x)[0]
        by_class = dict(zip(self.model.classes_, proba))
        self.recent.append([by_class.get(c, 0.0) for c in CLASS_ORDER])
        mean = np.mean(self.recent, axis=0)
        score = fault_score(dict(zip(CLASS_ORDER, mean)))
        self._hold(status_from_score(score))
        return {"fused": score, "status": self.shown,
                "details": {f"P({CLASS_LABEL[c]})": float(p) for c, p in zip(CLASS_ORDER, mean)}}

    def _hold(self, raw):
        """De-bouncing: the shown status changes only after HOLD windows in a row with the same new status."""
        if raw == self.shown:
            self.pending, self.pending_count = None, 0
            return
        if raw == self.pending:
            self.pending_count += 1
        else:
            self.pending, self.pending_count = raw, 1
        if self.pending_count >= HOLD:
            self.shown, self.pending, self.pending_count = raw, None, 0
