"""
ai_models/inference.py

Runs the 3 trained models + the fusion meta-model on LIVE data.

  - temperature + current  -> thermal LSTM  (needs the last 50 seconds)
  - tension                -> tension CNN   (needs the last 50 seconds)
  - vibration window       -> vibration CNN (1024 samples, arrives each second)
  - the 3 fault scores     -> logistic-regression meta-model -> fused score
"""

import os
from collections import deque

import joblib
import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
MODELS_DIR = os.path.join(ROOT, "ai_models", "saved_models")
PROCESSED_DIR = os.path.join(ROOT, "data", "processed")

SERIES_WINDOW = 50
VIBRATION_WINDOW = 1024
WARNING_THRESHOLD = 0.30
FAULT_THRESHOLD = 0.5


_COMPILED = {}


def run_model(model, x):
    """Output of a model for one input batch.

    model.predict() adds a fixed overhead of about 100 ms per call, and an LSTM
    called step by step (eager mode) needs about 300 ms for 50 time steps. So
    each Keras model is compiled once into a TensorFlow graph (tf.function) and
    then called directly. The numbers are the same. Other objects (the test
    stand-ins) keep using predict().
    """
    if hasattr(model, "layers"):
        fn = _COMPILED.get(id(model))
        if fn is None:
            import tensorflow as tf
            fn = tf.function(lambda t: model(t, training=False),
                             reduce_retracing=True)
            _COMPILED[id(model)] = fn
        return np.asarray(fn(np.asarray(x, dtype=np.float32)))
    return np.asarray(model.predict(x, verbose=0))


def status_from_score(fused_score):
    if fused_score >= FAULT_THRESHOLD:
        return "FAULT"
    if fused_score >= WARNING_THRESHOLD:
        return "WARNING"
    return "HEALTHY"


class HealthMonitor:
    trigger_sensor = "vibration"      # the prediction runs when this sensor's message arrives

    def __init__(self, vib_model, thermal_model, tension_model,
                 vib_scaler, thermal_scaler, tension_scaler, meta_model):
        self.vib_model = vib_model
        self.thermal_model = thermal_model
        self.tension_model = tension_model
        self.vib_scaler = vib_scaler
        self.thermal_scaler = thermal_scaler
        self.tension_scaler = tension_scaler
        self.meta_model = meta_model
        self.buffers = {
            "temperature": deque(maxlen=SERIES_WINDOW),
            "current": deque(maxlen=SERIES_WINDOW),
            "tension": deque(maxlen=SERIES_WINDOW),
        }

    @classmethod
    def load(cls):
        from tensorflow import keras

        def model(name):
            return keras.models.load_model(os.path.join(MODELS_DIR, name))

        def scaler(name):
            return joblib.load(os.path.join(PROCESSED_DIR, name))

        return cls(
            model("vibration_model.keras"),
            model("thermal_model.keras"),
            model("tension_model.keras"),
            scaler("scaler.pkl"),
            scaler("thermal_scaler.pkl"),
            scaler("tension_scaler.pkl"),
            joblib.load(os.path.join(MODELS_DIR, "fusion_meta_model.pkl")),
        )

    def clone(self):
        """A new monitor for another machine: same loaded models, fresh reading buffers."""
        return HealthMonitor(self.vib_model, self.thermal_model, self.tension_model,
                             self.vib_scaler, self.thermal_scaler, self.tension_scaler,
                             self.meta_model)

    def add_reading(self, sensor, value):
        if sensor in self.buffers:
            self.buffers[sensor].append(float(value))

    def ready(self):
        return all(len(b) == SERIES_WINDOW for b in self.buffers.values())

    def _vibration_score(self, window):
        window = np.asarray(window, dtype=float)
        if window.shape != (VIBRATION_WINDOW,):
            raise ValueError(f"vibration window must have {VIBRATION_WINDOW} samples")
        x = self.vib_scaler.transform(window.reshape(1, -1)).reshape(1, VIBRATION_WINDOW, 1)
        probs = run_model(self.vib_model, x)[0]
        return float(1.0 - probs[0])          # 1 - P(normal)

    def _thermal_score(self):
        # interleaved [t0, c0, t1, c1, ...] exactly like training
        series = np.stack([self.buffers["temperature"], self.buffers["current"]], axis=1)
        x = self.thermal_scaler.transform(series.reshape(1, -1)).reshape(1, SERIES_WINDOW, 2)
        return float(run_model(self.thermal_model, x)[0][0])

    def _tension_score(self):
        series = np.asarray(self.buffers["tension"], dtype=float)
        x = self.tension_scaler.transform(series.reshape(1, -1)).reshape(1, SERIES_WINDOW, 1)
        return float(run_model(self.tension_model, x)[0][0])

    def predict(self, vibration_window):
        """Returns None while warming up, else a dict of scores + status."""
        if not self.ready():
            return None
        vib = self._vibration_score(vibration_window)
        thermal = self._thermal_score()
        tension = self._tension_score()
        fused = float(self.meta_model.predict_proba(np.array([[vib, thermal, tension]]))[0][1])
        return {"vibration": vib, "thermal": thermal, "tension": tension,
                "fused": fused, "status": status_from_score(fused)}
