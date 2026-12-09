"""
communication/mqtt_subscriber.py

Listens to ALL machines (topics  <root>/<machine>/<sensor>), stores the readings,
runs the AI of each machine's profile (fusion, start-up, hydraulic, lab prototype), and raises alerts:

  * AI alert   : ONE alert each time a machine's status changes into WARNING or FAULT
  * Limit alert: ONE alert when a sensor stays beyond its safety limit (rule-based:
                 over-temperature, over-current, under/over-voltage, high humidity).
                 Humidity has no AI model: it is monitored by this rule only.

A machine that sends data for the first time is added to the machines list automatically.

Run with:
    python communication/mqtt_subscriber.py
"""

import json
import os
import re
import sys

import numpy as np

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from database import db_manager  # noqa: E402

# By default the platform listens to the local Mosquitto broker. To read another broker
# (for example the ESP32 simulation), set these variables before starting:
#   set MQTT_HOST=broker.hivemq.com
#   set MQTT_ROOT=aiot10-setif-2026        (the ESP32 publishes <root>/machine1/<sensor>)
MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_ROOT = os.environ.get("MQTT_ROOT", "factory")

SENSORS = ("vibration", "temperature", "current", "tension", "humidity",
           "temperature2", "temperature3", "temperature4", "power", "vibration_mms",
           "startup_current", "startup_peak", "startup_duration",
           "vibration_rms", "vibration_low", "vibration_mid", "vibration_high", "vibration_peak")
WINDOW_SENSORS = ("vibration", "startup_current")      # messages that carry {"samples": [...]}
TOPICS = [(f"{MQTT_ROOT}/+/{name}", 0) for name in SENSORS]
MACHINE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")

# Only used for the "in range / out of range" tag: (reference, allowed deviation), per profile
RANGE_CHECK = {
    "vibration": (0.0, 0.12),
    "temperature": (45.0, 8.0),
    "current": (10.0, 2.5),
    "tension": (230.0, 12.0),
    "humidity": (50.0, 25.0),
}
PROFILE_RANGES = {
    "fusion": RANGE_CHECK,
    "startup": {},                                    # start-ups are judged by the AI model only
    # hydraulic rig: healthy cooler gives about 36/42/39/31 degC, 2550 W, 0.55 mm/s
    "hydraulic": {
        "temperature": (36.0, 7.0), "temperature2": (42.0, 7.0), "temperature3": (39.0, 7.0),
        "temperature4": (31.0, 7.0), "power": (2550.0, 100.0), "vibration_mms": (0.55, 0.15),
    },
    # lab prototype (12 V motor): only the rule-based sensors have a range; the vibration bands and the
    # current are judged by the AI model / not used
    "prototype": {"temperature": (30.0, 20.0), "tension": (12.0, 1.5), "humidity": (50.0, 30.0)},
}

# Safety limits (rule-based alarms): sensor -> (low limit, high limit, name).  None = no limit.
# Values are for the simulator scale (230 V, 10 A, 45 C). Adapt them to the real machine.
LIMITS = {
    "temperature": (None, 60.0, "Over-temperature"),
    "current": (None, 14.0, "Over-current (possible blocked rotor)"),
    "tension": (207.0, 253.0, "Voltage out of range"),
    "humidity": (None, 80.0, "High humidity"),
}
# Safety limits per profile. The lab prototype (Machine 4) runs on 12 V: its current sensor (ACS712) is not
# reliable at this motor's current, so there is NO current limit for it.
PROFILE_LIMITS = {
    "fusion": LIMITS,
    "prototype": {
        "temperature": (None, 50.0, "Over-temperature"),
        "tension": (10.5, 13.5, "Supply voltage out of range"),
        "humidity": (None, 80.0, "High humidity"),
    },
}
LIMIT_CONFIRM = 3          # consecutive readings beyond the limit before an alert is raised

monitor = None             # fusion monitor (CWRU + simulated sensors); others are clones sharing its models
hydraulic_monitor = None   # monitor of the hydraulic-rig profile
startup_monitor = None     # monitor of the start-up profile (Machine 2)
prototype_monitor = None   # monitor of the lab prototype (Machine 4)
monitors = {}              # machine_id -> monitor of its profile
profiles = {}              # machine_id -> profile name
last_status = {}           # machine_id -> last AI status
limit_state = {}           # (machine_id, sensor) -> {"count": n, "active": bool}
known_machines = set()


def profile_of(machine_id):
    if machine_id not in profiles:
        m = db_manager.get_machine(machine_id)
        profiles[machine_id] = m["profile"] if m else "fusion"
    return profiles[machine_id]


def range_flag(sensor_type, value, profile="fusion"):
    rng = PROFILE_RANGES.get(profile, RANGE_CHECK).get(sensor_type)
    if rng is None:
        return False
    ref, allowed = rng
    return abs(value - ref) > allowed


def ensure_machine(machine_id):
    """Adds a machine that appears for the first time."""
    if machine_id in known_machines:
        return
    if db_manager.get_machine(machine_id) is None:
        db_manager.add_machine(machine_id, machine_id.replace("_", " ").title(),
                               "", "Added automatically (first data received)")
        print(f"New machine registered: {machine_id}")
    known_machines.add(machine_id)


def monitor_for(machine_id):
    if machine_id not in monitors:
        base = {"hydraulic": hydraulic_monitor, "startup": startup_monitor,
                "prototype": prototype_monitor}.get(profile_of(machine_id), monitor)
        monitors[machine_id] = base.clone() if base is not None else None
    return monitors[machine_id]


def handle_ai_result(result, machine_id="machine1"):
    global last_status
    if not isinstance(last_status, dict):
        last_status = {}
    details = result.get("details")
    db_manager.insert_prediction(result.get("vibration", 0.0), result.get("thermal", 0.0),
                                 result.get("tension", 0.0), result["fused"], result["status"],
                                 machine_id=machine_id, details=details)
    status = result["status"]
    previous = last_status.get(machine_id)
    if status != previous and status in ("WARNING", "FAULT"):
        severity = "critical" if status == "FAULT" else "warning"
        if details:
            parts = ", ".join(f"{k} {v:.2f}" for k, v in details.items())
            message = f"{status}: fault score {result['fused']:.2f} ({parts})"
        else:
            message = (f"{status}: fused fault probability {result['fused']:.2f} "
                       f"(vibration {result['vibration']:.2f}, thermal {result['thermal']:.2f}, "
                       f"tension {result['tension']:.2f})")
        db_manager.insert_alert("fusion", message, severity=severity, machine_id=machine_id)
        print(f"ALERT [{machine_id}]:", message)
    elif status != previous:
        print(f"[{machine_id}] status back to {status}")
    last_status[machine_id] = status


def check_limits(machine_id, sensor_type, value, profile="fusion"):
    """Rule-based alarm with confirmation: ONE alert when the limit is exceeded for
    LIMIT_CONFIRM readings in a row; re-armed when the value is back inside the limits."""
    rule = PROFILE_LIMITS.get(profile, LIMITS).get(sensor_type)
    if rule is None:
        return None
    low, high, name = rule
    below = low is not None and value < low
    above = high is not None and value > high
    state = limit_state.setdefault((machine_id, sensor_type), {"count": 0, "active": False})
    if not (below or above):
        state["count"] = 0
        state["active"] = False
        return None
    state["count"] += 1
    if state["count"] >= LIMIT_CONFIRM and not state["active"]:
        state["active"] = True
        direction = f"below {low}" if below else f"above {high}"
        message = f"{name}: {sensor_type} = {value:.2f} ({direction})"
        db_manager.insert_alert(sensor_type, message, severity="critical", machine_id=machine_id)
        print(f"LIMIT ALERT [{machine_id}]:", message)
        return message
    return None


def parse_topic(topic):
    """'factory/machine2/current' -> ('machine2', 'current'); None if not valid."""
    parts = topic.split("/")
    if len(parts) < 3:
        return None
    machine_id, sensor_type = parts[-2], parts[-1]
    if sensor_type not in SENSORS or not MACHINE_ID_RE.match(machine_id):
        return None
    return machine_id, sensor_type


def on_connect(client, userdata, flags, reason_code, properties=None):
    print("Connected to broker. Subscribing...")
    client.subscribe(TOPICS)
    print("Listening. Waiting for sensor data...")


def process_message(topic, payload):
    parsed = parse_topic(topic)
    if parsed is None:
        return
    machine_id, sensor_type = parsed
    try:
        data = json.loads(payload)
        samples = None
        if sensor_type in WINDOW_SENSORS:
            samples = np.asarray(data["samples"], dtype=float)
            value = float(np.sqrt(np.mean(samples ** 2)))     # RMS for the dashboard
        else:
            value = float(data["value"])
    except Exception as e:
        print(f"Bad payload on {topic}: {e}")
        return

    ensure_machine(machine_id)
    profile = profile_of(machine_id)
    db_manager.insert_reading(sensor_type, value, range_flag(sensor_type, value, profile),
                              machine_id=machine_id)
    if profile in PROFILE_LIMITS:
        check_limits(machine_id, sensor_type, value, profile)

    if sensor_type == "humidity":
        return                                   # humidity: rule-based only
    m = monitor_for(machine_id)
    if m is None:
        return
    if sensor_type != m.trigger_sensor:
        m.add_reading(sensor_type, value)
        return
    m.add_reading(sensor_type, value)            # (the trigger sensor can also be a model input)

    try:
        result = m.predict(samples if sensor_type in WINDOW_SENSORS else None)
    except Exception as e:
        print(f"AI prediction failed [{machine_id}]:", e)
        return
    if result is None:
        print(f"[{machine_id}] AI warming up...", end="\r")
        return
    handle_ai_result(result, machine_id)


def on_message(client, userdata, msg):
    process_message(msg.topic, msg.payload.decode(errors="replace"))


def main():
    global monitor
    import paho.mqtt.client as mqtt
    db_manager.init_db()
    for m in db_manager.list_machines():
        known_machines.add(m["id"])
    print("Loading AI models (takes a few seconds)...")
    from ai_models.inference import HealthMonitor
    monitor = HealthMonitor.load()
    global hydraulic_monitor, startup_monitor, prototype_monitor
    try:
        from ai_models.startup_model import StartupMonitor
        startup_monitor = StartupMonitor.load()
    except Exception as e:
        print("Start-up model not loaded (machines with this profile will not get AI):", e)
        print("   -> fix: run  python ai_models\\train_startup.py  once, then restart the listener.")
    try:
        from ai_models.hydraulic_model import HydraulicMonitor
        hydraulic_monitor = HydraulicMonitor.load()
    except Exception as e:
        print("Hydraulic model not loaded (machines with this profile will not get AI):", e)
    try:
        from ai_models.prototype_model import PrototypeMonitor
        prototype_monitor = PrototypeMonitor.load()
    except Exception as e:
        print("Prototype model not loaded (Machine 4 will not get AI):", e)
        print("   -> fix: run  python ai_models\\train_prototype.py  once, then restart the listener.")
    print("Models loaded.")

    client = mqtt.Client()
    client.on_connect = on_connect
    client.on_message = on_message
    print(f"Broker: {MQTT_HOST}:{MQTT_PORT}  topics: {MQTT_ROOT}/<machine>/<sensor>")
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    client.loop_forever()


if __name__ == "__main__":
    main()
