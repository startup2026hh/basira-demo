"""
edge/simulate_sensors.py

Simulated machine publishing 4 sensors over MQTT every second:
  temperature, current, tension : {"t": ..., "value": ...}
  vibration                     : {"t": ..., "samples": [1024 floats]}

Vibration is REPLAYED from the real CWRU recordings (last 20% of each file,
the part never used for training): normal.mat when healthy, one random fault
file when faulty. Vibration is published LAST each second so the listener
already holds the other 3 readings when it runs the AI.

Faults can be switched ON/OFF per sensor group from the dashboard (sidebar
"Fault injection"): the dashboard sends a message on CONTROL_TOPIC and this
simulator reacts immediately. Or use a fixed schedule:
    python edge/simulate_sensors.py --fault-at 60
"""

import argparse
import json
import math
import os
import random
import time

import numpy as np
from scipy.io import loadmat

ROOT = "factory"
MACHINES = ("machine1", "machine2", "machine3")
# Each machine has all sensors; the machines differ in the fault they can show in the demo:
#   machine1 = bearing fault (vibration), machine2 = voltage faults, machine3 = overheating
#   (+ humidity rising). Machines 2 and 3 are SIMULATED (no CWRU data for them).
SENSORS = ("temperature", "current", "tension", "humidity")


# Which data source feeds each machine:
#   "fusion"    = vibration replayed from CWRU recordings + simulated temperature/current/voltage/humidity
#   "hydraulic" = real recordings of a hydraulic test rig (UCI / ZeMA), replayed cycle by cycle
#   "startup"   = real start-up currents of induction motors (AGH), one start-up every 10 seconds
MACHINE_PROFILES = {"machine1": "fusion", "machine2": "startup", "machine3": "hydraulic"}
HYDRAULIC_SENSORS = ("temperature", "temperature2", "temperature3", "temperature4", "power",
                     "vibration_mms")          # vibration_mms is published LAST


STARTUP_SENSORS = ("tension", "startup_peak", "startup_duration", "startup_current")   # samples LAST


def topics_for(machine):
    return {s: f"{ROOT}/{machine}/{s}"
            for s in SENSORS + ("vibration",) + HYDRAULIC_SENSORS + STARTUP_SENSORS}


def control_topic(machine):
    return f"{ROOT}/{machine}/control"       # {"vibration": bool, "thermal": bool, "tension": bool}


TOPICS = topics_for("machine1")              # kept for compatibility with older code/tests
CONTROL_TOPIC = control_topic("machine1")
CWRU_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "raw", "cwru")
WINDOW_SIZE = 1024
NOMINAL_VOLTAGE = 230.0
FAULT_FILES = ["inner_race_fault", "ball_fault", "outer_race_fault"]


def load_de_signal(mat_path):
    mat = loadmat(mat_path)
    key = [k for k in mat if k.endswith("_DE_time")][0]
    return mat[key].flatten()


class VibrationReplay:
    def __init__(self, cwru_dir=CWRU_DIR):
        self.signals = {}
        for name in ["normal"] + FAULT_FILES:
            sig = load_de_signal(os.path.join(cwru_dir, name + ".mat"))
            self.signals[name] = sig[int(len(sig) * 0.8):]   # unseen test part
        self.fault_name = random.choice(FAULT_FILES)

    def window(self, faulty):
        signal = self.signals[self.fault_name if faulty else "normal"]
        start = random.randint(0, len(signal) - WINDOW_SIZE)
        return signal[start:start + WINDOW_SIZE]


def gen_temperature(fault_elapsed, t=0):
    base = 45.0 + 2.0 * math.sin(2 * math.pi * 0.02 * t)   # same slow wave as the training data
    if fault_elapsed is not None:
        base += min(20.0, 0.2 * fault_elapsed)      # slow overheating
    return base + random.gauss(0, 0.8)


def gen_current(fault_elapsed):
    value = 10.0 + random.gauss(0, 0.6)
    if fault_elapsed is not None and random.random() < 0.06:
        value += random.uniform(1.0, 3.0) * random.choice([-1, 1])   # spikes
    return value


def gen_tension(t, fault_elapsed):
    value = NOMINAL_VOLTAGE + 1.0 * math.sin(2 * math.pi * 0.03 * t) + random.gauss(0, 2.0)
    if fault_elapsed is not None and (fault_elapsed % 25) < 15:
        value -= 16.0                                # repeated voltage sags
    return value


def gen_humidity(fault_elapsed, t=0):
    """Ambient humidity (%). With the thermal fault it slowly rises (leak / damp environment)."""
    base = 45.0 + 3.0 * math.sin(2 * math.pi * 0.01 * t)
    if fault_elapsed is not None:
        base += min(45.0, 0.5 * fault_elapsed)
    return min(100.0, base + random.gauss(0, 0.8))


def sample_modalities(t, fe_vib, fe_thermal, fe_tension, replay):
    """Each group has its own fault_elapsed (None = healthy)."""
    return {
        "temperature": gen_temperature(fe_thermal, t),
        "current": gen_current(fe_thermal),
        "tension": gen_tension(t, fe_tension),
        "humidity": gen_humidity(fe_thermal, t),
        "vibration": replay.window(fe_vib is not None),
    }


def sample_second(t, fault_elapsed, replay):
    return sample_modalities(t, fault_elapsed, fault_elapsed, fault_elapsed, replay)


def messages_from_sample(t, s, machine="machine1"):
    """List of (topic, payload) - vibration LAST."""
    topics = topics_for(machine)
    msgs = []
    for sensor in SENSORS:
        msgs.append((topics[sensor], json.dumps({"t": t, "value": round(s[sensor], 3)})))
    samples = [round(float(v), 5) for v in s["vibration"]]
    msgs.append((topics["vibration"], json.dumps({"t": t, "samples": samples})))
    return msgs


def build_messages(t, fault_elapsed, replay, machine="machine1"):
    return messages_from_sample(t, sample_second(t, fault_elapsed, replay), machine)


class HydraulicReplay:
    """Replays REAL hydraulic-rig cycles (60 s each, one value per second).

    Healthy: random cycles with a healthy cooler. Cooling fault ON: the first 60 s replay cycles
    with reduced cooler efficiency (20 %), then cycles close to total failure (3 %), like a
    cooler that gets worse. Only cycles from the held-out test combinations are used (never seen
    by the model during training)."""

    def __init__(self, path=None):
        import json
        path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data",
                                    "processed", "hydraulic_replay.npz")
        d = np.load(path)
        self.temps, self.power, self.vib, self.labels = d["temps"], d["power"], d["vib"], d["labels"]
        results = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "ai_models",
                               "hydraulic_results.json")
        try:
            with open(results) as f:
                test_ids = set(json.load(f)["test_cycle_ids"])
        except Exception:
            test_ids = set(range(len(self.labels)))
        self.by_class = {c: [i for i in test_ids if self.labels[i, 0] == c] for c in (100, 20, 3)}
        self.cycle = None
        self.cycle_class = None
        self.pos = 60

    def _wanted_class(self, fault_elapsed):
        if fault_elapsed is None:
            return 100
        return 20 if fault_elapsed < 60 else 3

    def sample(self, fault_elapsed):
        want = self._wanted_class(fault_elapsed)
        if self.pos >= 60 or want != self.cycle_class:
            self.cycle = random.choice(self.by_class[want])
            self.cycle_class = want
            self.pos = 0
        i, k = self.cycle, self.pos
        self.pos += 1
        t = self.temps[i, k]
        return {"temperature": float(t[0]), "temperature2": float(t[1]),
                "temperature3": float(t[2]), "temperature4": float(t[3]),
                "power": float(self.power[i, k]), "vibration_mms": float(self.vib[i, k])}


def hydraulic_messages(t, sample, machine):
    topics = topics_for(machine)
    return [(topics[s], json.dumps({"t": t, "value": round(sample[s], 3)})) for s in HYDRAULIC_SENSORS]


class StartupReplay:
    """Replays REAL start-up currents (AGH recordings), one start-up every PERIOD seconds.
    Condition chosen by the demo switches: healthy / 1 broken bar / 2 broken bars / damaged ring.
    Only the held-out start-ups (never seen by the model in training) are used."""
    PERIOD = 10

    def __init__(self, path=None):
        import json
        base = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
        d = np.load(path or os.path.join(base, "data", "processed", "startup_replay.npz"))
        parts = np.split(d["flat"], np.cumsum(d["lengths"])[:-1])
        names = list(d["names"])
        try:
            with open(os.path.join(base, "ai_models", "startup_results.json")) as f:
                allowed = set(json.load(f)["test_names"])
        except Exception:
            allowed = set(names)
        self.by_class = {}
        for n, c, v, sig in zip(names, d["classes"], d["volts"], parts):
            if n in allowed:
                self.by_class.setdefault(str(c), []).append((int(v), sig))

    @staticmethod
    def condition(desired):
        if desired.get("ring"):
            return "pi"
        if desired.get("bar2"):
            return "p2"
        if desired.get("bar1"):
            return "p1"
        return "p0"

    def sample(self, t, desired):
        """A dict for the start-up that happens at second t, else None."""
        if t % self.PERIOD != 0:
            return None
        volts, sig = random.choice(self.by_class[self.condition(desired)])
        return {"tension": float(volts), "startup_peak": float(np.abs(sig).max()),
                "startup_duration": len(sig) / 1150.748, "samples": [round(float(v), 4) for v in sig]}


def startup_messages(t, sample, machine):
    topics = topics_for(machine)
    msgs = [(topics[s], json.dumps({"t": t, "value": round(sample[s], 3)}))
            for s in ("tension", "startup_peak", "startup_duration")]
    msgs.append((topics["startup_current"], json.dumps({"t": t, "samples": sample["samples"]})))
    return msgs


CORE_GROUPS = ("vibration", "thermal", "tension")
GROUPS = CORE_GROUPS + ("bar1", "bar2", "ring")
GROUP_LABELS = {"bar1": "1 broken rotor bar", "bar2": "2 broken rotor bars", "ring": "damaged end ring",
                "vibration": "bearing fault (vibration)",
                "thermal": "overheating / cooling fault",
                "tension": "voltage faults (tension)"}


def parse_control(payload, desired):
    """Updates the 'desired' dict from a control message. Bad messages are ignored."""
    try:
        data = json.loads(payload)
        for g in GROUPS:
            if g in data:
                desired[g] = bool(data[g])
        return True
    except Exception as e:
        print(f"Bad control message: {e}")
        return False


def apply_desired(faults, desired, t, replay, machine="machine1"):
    """Starts/stops faults so that 'faults' (group -> start second or None) matches 'desired'."""
    for g in GROUPS:
        if desired[g] and faults[g] is None:
            faults[g] = t
            if g == "vibration" and replay is not None:
                replay.fault_name = random.choice(FAULT_FILES)
                print(f"[{machine} t={t}s] FAULT ON: {GROUP_LABELS[g]} - type: {replay.fault_name}")
            else:
                print(f"[{machine} t={t}s] FAULT ON: {GROUP_LABELS[g]}")
        elif not desired[g] and faults[g] is not None:
            faults[g] = None
            print(f"[{machine} t={t}s] fault off: {GROUP_LABELS[g]}")


def main(duration_seconds, fault_at, fault_for, interval, machines=MACHINES):
    import paho.mqtt.client as mqtt

    def make_replay(m):
        kind = MACHINE_PROFILES.get(m)
        return (HydraulicReplay() if kind == "hydraulic" else StartupReplay() if kind == "startup"
                else VibrationReplay())

    replay = {m: make_replay(m) for m in machines}    # separate random windows per machine
    desired = {m: {g: False for g in GROUPS} for m in machines}
    faults = {m: {g: None for g in GROUPS} for m in machines}

    def on_connect(client, userdata, flags, rc, properties=None):
        for m in machines:
            client.subscribe(control_topic(m))

    def on_message(client, userdata, msg):
        parts = msg.topic.split("/")
        if len(parts) >= 2 and parts[-2] in desired:
            parse_control(msg.payload.decode(errors="replace"), desired[parts[-2]])

    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect("localhost", 1883, keepalive=60)
    client.loop_start()

    if fault_at >= 0:
        print(f"A scheduled fault (machine1, all sensors) will start at t={fault_at}s")
    print(f"Simulator running ({', '.join(machines)}). Inject faults from the platform "
          "(Real-time monitoring page).")
    t = 0
    try:
        while t < duration_seconds:
            if fault_at >= 0 and "machine1" in desired:
                if t == fault_at:
                    for g in CORE_GROUPS:
                        desired["machine1"][g] = True
                if fault_for > 0 and t == fault_at + fault_for:
                    for g in CORE_GROUPS:
                        desired["machine1"][g] = False
            for m in machines:
                fe = {g: (t - faults[m][g] if faults[m][g] is not None else None) for g in GROUPS}
                if MACHINE_PROFILES.get(m) == "startup":
                    apply_desired(faults[m], desired[m], t, None, m)
                    one = replay[m].sample(t, desired[m])
                    messages = startup_messages(t, one, m) if one else []
                elif MACHINE_PROFILES.get(m) == "hydraulic":
                    apply_desired(faults[m], {**desired[m], "vibration": False, "tension": False},
                                  t, None, m)
                    fe = {g: (t - faults[m][g] if faults[m][g] is not None else None) for g in GROUPS}
                    sample = replay[m].sample(fe["thermal"])
                    messages = hydraulic_messages(t, sample, m)
                else:
                    apply_desired(faults[m], desired[m], t, replay[m], m)
                    fe = {g: (t - faults[m][g] if faults[m][g] is not None else None) for g in GROUPS}
                    sample = sample_modalities(t, fe["vibration"], fe["thermal"], fe["tension"], replay[m])
                    messages = messages_from_sample(t, sample, m)
                for topic, payload in messages:
                    client.publish(topic, payload)
            t += 1
            time.sleep(interval)
    except KeyboardInterrupt:
        pass
    client.loop_stop()
    client.disconnect()
    print("Simulation finished.")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--duration", type=int, default=300, help="seconds to run")
    p.add_argument("--fault-at", type=int, default=-1, help="second when the fault starts (-1 = never)")
    p.add_argument("--fault-for", type=int, default=0, help="fault length in seconds (0 = until the end)")
    p.add_argument("--interval", type=float, default=1.0, help="seconds between messages")
    a = p.parse_args()
    main(a.duration, a.fault_at, a.fault_for, a.interval)
