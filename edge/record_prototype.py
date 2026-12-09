"""
edge/record_prototype.py

Records the Machine 4 prototype (ESP32) into a CSV file, with a label that says what the
motor is doing. One row is written per ESP32 cycle (about once per second).

Run (venv active, Mosquitto running, ESP32 running):
    python edge\\record_prototype.py LABEL SECONDS

Examples:
    python edge\\record_prototype.py normal 120
    python edge\\record_prototype.py unbalance 120

The file is saved in  data\\prototype\\LABEL_YYYYMMDD_HHMMSS.csv
The first 5 seconds are not saved (the motor and the sensors settle).

By default it listens to the test topics  aiot10-test/machine4/<sensor>.
Change with:  set MQTT_ROOT=factory   and   set MQTT_HOST=...
"""

import csv
import datetime
import json
import os
import sys
import time

MQTT_HOST = os.environ.get("MQTT_HOST", "localhost")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_ROOT = os.environ.get("MQTT_ROOT", "aiot10-test")
MACHINE = os.environ.get("MACHINE_ID", "machine4")

SENSORS = ("temperature", "humidity", "tension", "current",
           "vibration_peak", "vibration_low", "vibration_mid", "vibration_high", "vibration_rms")
TRIGGER = "vibration_rms"          # the ESP32 publishes it LAST in each cycle
SETTLE_SECONDS = 5
COLUMNS = ("time", "label") + SENSORS

ROOT_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
OUT_DIR = os.path.join(ROOT_DIR, "data", "prototype")


class Recorder:
    """Collects the latest value of each sensor and writes one row when the trigger arrives."""

    def __init__(self, label, seconds, writer=None, clock=time.time):
        self.label = label
        self.seconds = seconds
        self.writer = writer
        self.clock = clock
        self.latest = {}
        self.rows = []
        self.start = None
        self.done = False

    def handle(self, topic, payload):
        parts = topic.split("/")
        if len(parts) < 3 or parts[-2] != MACHINE or parts[-1] not in SENSORS:
            return None
        try:
            value = float(json.loads(payload)["value"])
        except Exception:
            return None
        sensor = parts[-1]
        self.latest[sensor] = value
        if sensor != TRIGGER:
            return None
        if any(s not in self.latest for s in SENSORS):
            return None                      # the first cycle is not complete yet
        now = self.clock()
        if self.start is None:
            self.start = now
        elapsed = now - self.start
        if elapsed < SETTLE_SECONDS:
            return ("settling", elapsed)
        if elapsed > self.seconds + SETTLE_SECONDS:
            self.done = True
            return ("done", elapsed)
        row = [datetime.datetime.now().isoformat(timespec="seconds"), self.label] + \
              [round(self.latest[s], 4) for s in SENSORS]
        self.rows.append(row)
        if self.writer is not None:
            self.writer.writerow(row)
        return ("row", elapsed)


def summary(rows):
    lines = []
    for i, name in enumerate(SENSORS):
        vals = [float(r[2 + i]) for r in rows]
        if vals:
            lines.append(f"  {name:15s} mean {sum(vals) / len(vals):9.4f}   min {min(vals):9.4f}   max {max(vals):9.4f}")
    return "\n".join(lines)


def main():
    if len(sys.argv) != 3:
        print(__doc__)
        sys.exit(1)
    label = sys.argv[1]
    seconds = int(sys.argv[2])

    import paho.mqtt.client as mqtt

    os.makedirs(OUT_DIR, exist_ok=True)
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    path = os.path.join(OUT_DIR, f"{label}_{stamp}.csv")
    f = open(path, "w", newline="")
    writer = csv.writer(f)
    writer.writerow(COLUMNS)
    rec = Recorder(label, seconds, writer)

    def on_connect(client, userdata, flags, rc, properties=None):
        client.subscribe(f"{MQTT_ROOT}/{MACHINE}/#")
        print(f"Listening to {MQTT_ROOT}/{MACHINE}/#  ({MQTT_HOST}:{MQTT_PORT})")
        print(f"Recording '{label}' for {seconds} s (after {SETTLE_SECONDS} s of settling)...")

    def on_message(client, userdata, msg):
        res = rec.handle(msg.topic, msg.payload.decode(errors="replace"))
        if res is None:
            return
        kind, elapsed = res
        if kind == "row":
            v = dict(zip(SENSORS, rec.rows[-1][2:]))
            print(f"{len(rec.rows):4d}  V {v['tension']:6.2f}  I {v['current']:6.3f}  "
                  f"low {v['vibration_low']:.4f}  mid {v['vibration_mid']:.4f}  "
                  f"high {v['vibration_high']:.4f}  rms {v['vibration_rms']:.4f}", end="\r")
        elif kind == "done":
            client.disconnect()

    try:
        client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)   # paho 2.x
    except AttributeError:
        client = mqtt.Client()                                   # paho 1.x
    client.on_connect = on_connect
    client.on_message = on_message
    client.connect(MQTT_HOST, MQTT_PORT, keepalive=60)
    try:
        client.loop_forever()
    except KeyboardInterrupt:
        print("\nStopped by the user.")
    finally:
        f.close()

    print(f"\nSaved {len(rec.rows)} rows in {path}")
    if rec.rows:
        print(summary(rec.rows))
    else:
        print("No rows saved: is the ESP32 running, and is MQTT_ROOT correct?")


if __name__ == "__main__":
    main()
