"""
database/db_manager.py

SQLite storage for the AIoT-10 platform:
  readings, alerts, predictions  (every row belongs to a machine: machine_id)
  machines                       (the list of monitored machines)
  tasks                          (maintenance tasks)

An old sensors.db keeps its data: missing columns/tables are added by init_db().
All functions that existed before still work; machine_id is an optional keyword
that defaults to "machine1".
"""

import json
import os
import sqlite3
from datetime import datetime

DB_PATH = os.path.join(os.path.dirname(__file__), "sensors.db")
DEFAULT_MACHINE = "machine1"

TASK_STATUSES = ("open", "in_progress", "done")
ALL_SENSORS = ("vibration", "temperature", "current", "tension", "humidity",
               "temperature2", "temperature3", "temperature4", "power", "vibration_mms",
               "startup_current", "startup_peak", "startup_duration",
               "vibration_rms", "vibration_low", "vibration_mid", "vibration_high", "vibration_peak")
PROFILES = ("fusion", "hydraulic", "startup", "prototype")   # which AI model set a machine uses (see ai_models/)

DEFAULT_MACHINES = [
    # id, name, location, description, profile
    ("machine1", "Machine 1 (CWRU replay)", "Demo",
     "Public CWRU bearing dataset replayed as sensor data. Fault: bearing (vibration)", "fusion"),
    ("machine2", "Machine 2: Induction motor start-up monitor (AGH replay)", "Demo",
     "Real start-up currents of induction motors (AGH University of Krakow). "
     "Fault: broken rotor bars / damaged end ring", "startup"),
    ("machine3", "Machine 3: Hydraulic power unit (UCI rig replay)", "Demo",
     "Real recordings of a hydraulic test rig (ZeMA). Fault: cooler efficiency loss (overheating)",
     "hydraulic"),
    ("machine4", "Machine 4: Lab prototype (ESP32 + 12 V motor, live sensors)", "Lab",
     "Our own prototype, live data (not a replay): MPU6050 vibration, DHT22, voltage sensor on a small 12 V "
     "geared motor. Faults staged by hand: unbalance / loose fixing (mechanical), overload (friction)",
     "prototype"),
]


def get_connection():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = None
    return conn


def _now():
    return datetime.utcnow().isoformat()


def _columns(conn, table):
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


def _add_column(conn, table, column, definition):
    if column not in _columns(conn, table):
        conn.execute(f"ALTER TABLE {table} ADD COLUMN {column} {definition}")


def init_db():
    conn = get_connection()
    cur = conn.cursor()
    cur.execute("""CREATE TABLE IF NOT EXISTS readings (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        sensor_type TEXT NOT NULL,
        value REAL NOT NULL,
        is_anomaly INTEGER DEFAULT 0)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS alerts (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        sensor_type TEXT NOT NULL,
        message TEXT NOT NULL,
        severity TEXT NOT NULL)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        timestamp TEXT NOT NULL,
        vibration_score REAL NOT NULL,
        thermal_score REAL NOT NULL,
        tension_score REAL NOT NULL,
        fused_score REAL NOT NULL,
        status TEXT NOT NULL)""")
    cur.execute("""CREATE TABLE IF NOT EXISTS machines (
        id TEXT PRIMARY KEY,
        name TEXT NOT NULL,
        location TEXT DEFAULT '',
        description TEXT DEFAULT '',
        created TEXT NOT NULL,
        profile TEXT NOT NULL DEFAULT 'fusion')""")
    cur.execute("""CREATE TABLE IF NOT EXISTS tasks (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        created TEXT NOT NULL,
        machine_id TEXT NOT NULL,
        title TEXT NOT NULL,
        problem TEXT DEFAULT '',
        assigned_to TEXT DEFAULT '',
        status TEXT NOT NULL DEFAULT 'open',
        due_date TEXT DEFAULT '',
        completed TEXT DEFAULT '',
        created_by TEXT DEFAULT '',
        alert_id INTEGER)""")

    # migration of databases created before the platform existed
    for table in ("readings", "alerts", "predictions"):
        _add_column(conn, table, "machine_id", f"TEXT NOT NULL DEFAULT '{DEFAULT_MACHINE}'")
    _add_column(conn, "machines", "profile", "TEXT NOT NULL DEFAULT 'fusion'")
    _add_column(conn, "predictions", "details", "TEXT DEFAULT ''")
    _add_column(conn, "alerts", "status", "TEXT NOT NULL DEFAULT 'new'")
    _add_column(conn, "alerts", "acknowledged_by", "TEXT DEFAULT ''")
    _add_column(conn, "alerts", "acknowledged_at", "TEXT DEFAULT ''")

    cur.execute("CREATE INDEX IF NOT EXISTS idx_readings ON readings(machine_id, sensor_type, id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_pred ON predictions(machine_id, id)")
    cur.execute("CREATE INDEX IF NOT EXISTS idx_alerts ON alerts(machine_id, status, id)")

    if cur.execute("SELECT COUNT(*) FROM machines").fetchone()[0] == 0:
        for mid, name, loc, desc, profile in DEFAULT_MACHINES:
            cur.execute("INSERT INTO machines (id, name, location, description, created, profile) "
                        "VALUES (?, ?, ?, ?, ?, ?)", (mid, name, loc, desc, _now(), profile))
    conn.commit()
    conn.close()


# ----------------------------------------------------------------- inserts
def insert_reading(sensor_type, value, is_anomaly=False, machine_id=DEFAULT_MACHINE):
    conn = get_connection()
    conn.execute(
        "INSERT INTO readings (timestamp, sensor_type, value, is_anomaly, machine_id) "
        "VALUES (?, ?, ?, ?, ?)",
        (_now(), sensor_type, float(value), int(bool(is_anomaly)), machine_id))
    conn.commit()
    conn.close()


def insert_alert(sensor_type, message, severity="warning", machine_id=DEFAULT_MACHINE):
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO alerts (timestamp, sensor_type, message, severity, machine_id) "
        "VALUES (?, ?, ?, ?, ?)", (_now(), sensor_type, message, severity, machine_id))
    conn.commit()
    alert_id = cur.lastrowid
    conn.close()
    return alert_id


def insert_prediction(vibration_score, thermal_score, tension_score, fused_score, status,
                      machine_id=DEFAULT_MACHINE, details=None):
    """details: optional dict of named scores (used by models that do not have the 3 standard scores)."""
    conn = get_connection()
    conn.execute(
        """INSERT INTO predictions
           (timestamp, vibration_score, thermal_score, tension_score, fused_score, status,
            machine_id, details)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
        (_now(), float(vibration_score), float(thermal_score),
         float(tension_score), float(fused_score), status, machine_id,
         json.dumps(details) if details else ""))
    conn.commit()
    conn.close()


# ------------------------------------------------- reads (old tuple format)
def get_recent_readings(sensor_type, limit=200, machine_id=DEFAULT_MACHINE):
    """[(timestamp, value, is_anomaly)] oldest -> newest."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT timestamp, value, is_anomaly FROM readings "
        "WHERE sensor_type = ? AND machine_id = ? ORDER BY id DESC LIMIT ?",
        (sensor_type, machine_id, limit)).fetchall()
    conn.close()
    return rows[::-1]


def get_recent_alerts(limit=20, machine_id=DEFAULT_MACHINE):
    """[(timestamp, sensor_type, message, severity)] newest first. machine_id=None -> all machines."""
    conn = get_connection()
    sql = "SELECT timestamp, sensor_type, message, severity FROM alerts"
    args = []
    if machine_id is not None:
        sql += " WHERE machine_id = ?"
        args.append(machine_id)
    rows = conn.execute(sql + " ORDER BY id DESC LIMIT ?", args + [limit]).fetchall()
    conn.close()
    return rows


def get_recent_predictions(limit=100, machine_id=DEFAULT_MACHINE):
    """[(timestamp, vib, thermal, tension, fused, status)] oldest -> newest."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT timestamp, vibration_score, thermal_score, tension_score, fused_score, status "
        "FROM predictions WHERE machine_id = ? ORDER BY id DESC LIMIT ?",
        (machine_id, limit)).fetchall()
    conn.close()
    return rows[::-1]


# ---------------------------------------------------------------- machines
def _machine_row(r):
    return {"id": r[0], "name": r[1], "location": r[2], "description": r[3], "created": r[4],
            "profile": r[5]}


def list_machines():
    conn = get_connection()
    rows = conn.execute("SELECT id, name, location, description, created, profile FROM machines "
                        "ORDER BY id").fetchall()
    conn.close()
    return [_machine_row(r) for r in rows]


def get_machine(machine_id):
    conn = get_connection()
    r = conn.execute("SELECT id, name, location, description, created, profile FROM machines "
                     "WHERE id = ?",
                     (machine_id,)).fetchone()
    conn.close()
    return _machine_row(r) if r else None


def add_machine(machine_id, name, location="", description="", profile="fusion"):
    """Returns False if the id already exists."""
    conn = get_connection()
    try:
        conn.execute("INSERT INTO machines (id, name, location, description, created, profile) "
                     "VALUES (?, ?, ?, ?, ?, ?)",
                     (machine_id, name, location, description, _now(), profile))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()


def update_machine(machine_id, name=None, location=None, description=None, profile=None):
    m = get_machine(machine_id)
    if m is None or (profile is not None and profile not in PROFILES):
        return False
    conn = get_connection()
    conn.execute("UPDATE machines SET name = ?, location = ?, description = ?, profile = ? WHERE id = ?",
                 (m["name"] if name is None else name,
                  m["location"] if location is None else location,
                  m["description"] if description is None else description,
                  m["profile"] if profile is None else profile, machine_id))
    conn.commit()
    conn.close()
    return True


def delete_machine(machine_id):
    """Removes the machine from the list. Its history stays in the database."""
    conn = get_connection()
    cur = conn.execute("DELETE FROM machines WHERE id = ?", (machine_id,))
    conn.commit()
    conn.close()
    return cur.rowcount > 0


def get_predictions_full(limit=100, machine_id=DEFAULT_MACHINE):
    """Predictions as dicts (with the optional 'details' scores), oldest -> newest."""
    conn = get_connection()
    rows = conn.execute(
        "SELECT timestamp, vibration_score, thermal_score, tension_score, fused_score, status, details "
        "FROM predictions WHERE machine_id = ? ORDER BY id DESC LIMIT ?", (machine_id, limit)).fetchall()
    conn.close()
    out = []
    for ts, v, th, te, f, st, det in rows[::-1]:
        try:
            details = json.loads(det) if det else None
        except ValueError:
            details = None
        out.append({"timestamp": ts, "vibration": v, "thermal": th, "tension": te,
                    "fused": f, "status": st, "details": details})
    return out


def latest_prediction(machine_id):
    """dict or None."""
    rows = get_predictions_full(limit=1, machine_id=machine_id)
    return rows[0] if rows else None


def clear_machine_data(machine_id):
    """Deletes the readings, predictions and alerts of one machine (e.g. after replacing
    simulated data by real data). Tasks are kept."""
    conn = get_connection()
    for table in ("readings", "predictions", "alerts"):
        conn.execute(f"DELETE FROM {table} WHERE machine_id = ?", (machine_id,))
    conn.commit()
    conn.close()


def latest_readings(machine_id):
    """{sensor_type: {"value":..., "timestamp":..., "is_anomaly":...}} - newest value per sensor."""
    conn = get_connection()
    out = {}
    for sensor in ALL_SENSORS:
        r = conn.execute(
            "SELECT value, timestamp, is_anomaly FROM readings "
            "WHERE machine_id = ? AND sensor_type = ? ORDER BY id DESC LIMIT 1",
            (machine_id, sensor)).fetchone()
        if r:
            out[sensor] = {"value": r[0], "timestamp": r[1], "is_anomaly": bool(r[2])}
    conn.close()
    return out


# ------------------------------------------------------------------ alerts
ALERT_COLS = "id, timestamp, machine_id, sensor_type, message, severity, status, acknowledged_by, acknowledged_at"


def _alert_row(r):
    keys = ("id", "timestamp", "machine_id", "sensor_type", "message", "severity",
            "status", "acknowledged_by", "acknowledged_at")
    return dict(zip(keys, r))


def list_alerts(machine_id=None, status=None, severity=None, limit=100):
    """Alerts as dicts, newest first. Filters are optional."""
    sql = f"SELECT {ALERT_COLS} FROM alerts"
    where, args = [], []
    for col, val in (("machine_id", machine_id), ("status", status), ("severity", severity)):
        if val:
            where.append(f"{col} = ?")
            args.append(val)
    if where:
        sql += " WHERE " + " AND ".join(where)
    conn = get_connection()
    rows = conn.execute(sql + " ORDER BY id DESC LIMIT ?", args + [limit]).fetchall()
    conn.close()
    return [_alert_row(r) for r in rows]


def get_alert(alert_id):
    conn = get_connection()
    r = conn.execute(f"SELECT {ALERT_COLS} FROM alerts WHERE id = ?", (alert_id,)).fetchone()
    conn.close()
    return _alert_row(r) if r else None


def acknowledge_alert(alert_id, username):
    """Marks an alert as acknowledged. Returns False if it does not exist."""
    conn = get_connection()
    cur = conn.execute(
        "UPDATE alerts SET status = 'acknowledged', acknowledged_by = ?, acknowledged_at = ? "
        "WHERE id = ?", (username, _now(), alert_id))
    conn.commit()
    conn.close()
    return cur.rowcount > 0


def acknowledge_all(username, machine_id=None):
    """Acknowledges every new alert (of one machine, or of all). Returns how many."""
    conn = get_connection()
    sql = ("UPDATE alerts SET status = 'acknowledged', acknowledged_by = ?, acknowledged_at = ? "
           "WHERE status = 'new'")
    args = [username, _now()]
    if machine_id:
        sql += " AND machine_id = ?"
        args.append(machine_id)
    cur = conn.execute(sql, args)
    conn.commit()
    conn.close()
    return cur.rowcount


def count_new_alerts(machine_id=None):
    conn = get_connection()
    if machine_id:
        n = conn.execute("SELECT COUNT(*) FROM alerts WHERE status = 'new' AND machine_id = ?",
                         (machine_id,)).fetchone()[0]
    else:
        n = conn.execute("SELECT COUNT(*) FROM alerts WHERE status = 'new'").fetchone()[0]
    conn.close()
    return n


# ------------------------------------------------------------------- tasks
TASK_COLS = "id, created, machine_id, title, problem, assigned_to, status, due_date, completed, created_by, alert_id"


def _task_row(r):
    keys = ("id", "created", "machine_id", "title", "problem", "assigned_to", "status",
            "due_date", "completed", "created_by", "alert_id")
    return dict(zip(keys, r))


def add_task(machine_id, title, problem="", assigned_to="", due_date="", created_by="",
             alert_id=None):
    conn = get_connection()
    cur = conn.execute(
        "INSERT INTO tasks (created, machine_id, title, problem, assigned_to, status, due_date, "
        "created_by, alert_id) VALUES (?, ?, ?, ?, ?, 'open', ?, ?, ?)",
        (_now(), machine_id, title, problem, assigned_to, due_date, created_by, alert_id))
    conn.commit()
    task_id = cur.lastrowid
    conn.close()
    return task_id


def list_tasks(machine_id=None, status=None, assigned_to=None, limit=500):
    sql = f"SELECT {TASK_COLS} FROM tasks"
    where, args = [], []
    for col, val in (("machine_id", machine_id), ("status", status), ("assigned_to", assigned_to)):
        if val:
            where.append(f"{col} = ?")
            args.append(val)
    if where:
        sql += " WHERE " + " AND ".join(where)
    conn = get_connection()
    rows = conn.execute(sql + " ORDER BY id DESC LIMIT ?", args + [limit]).fetchall()
    conn.close()
    return [_task_row(r) for r in rows]


def get_task(task_id):
    conn = get_connection()
    r = conn.execute(f"SELECT {TASK_COLS} FROM tasks WHERE id = ?", (task_id,)).fetchone()
    conn.close()
    return _task_row(r) if r else None


def update_task(task_id, **fields):
    """Allowed fields: title, problem, assigned_to, status, due_date. Returns False if not found
    or if a field/status is invalid."""
    allowed = {"title", "problem", "assigned_to", "status", "due_date"}
    if not fields or not set(fields) <= allowed:
        return False
    if "status" in fields:
        if fields["status"] not in TASK_STATUSES:
            return False
        fields["completed"] = _now() if fields["status"] == "done" else ""
    sets = ", ".join(f"{k} = ?" for k in fields)
    conn = get_connection()
    cur = conn.execute(f"UPDATE tasks SET {sets} WHERE id = ?", list(fields.values()) + [task_id])
    conn.commit()
    conn.close()
    return cur.rowcount > 0


def delete_task(task_id):
    conn = get_connection()
    cur = conn.execute("DELETE FROM tasks WHERE id = ?", (task_id,))
    conn.commit()
    conn.close()
    return cur.rowcount > 0


if __name__ == "__main__":
    init_db()
    print(f"Database initialized at: {DB_PATH}")
