"""
api/logic.py

Platform logic that does not depend on FastAPI (so it can be unit-tested without a web server):
machine health summaries, the overview numbers and the permission rules for tasks.
"""

import os
import sys
from datetime import datetime, timedelta

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))
from database import db_manager  # noqa: E402
import auth  # noqa: E402

ONLINE_SECONDS = 15          # a machine is "active" if a reading arrived in the last 15 s
LIMIT_ALARM_SECONDS = 120    # a recent unacknowledged limit alarm makes a HEALTHY machine WARNING
SENSORS = db_manager.ALL_SENSORS
FAULT_GROUPS = {
    "fusion": [("vibration", "Bearing fault (vibration)"),
               ("thermal", "Overheating (temperature + current + humidity)"),
               ("tension", "Voltage faults (tension)")],
    "hydraulic": [("thermal", "Cooling fault (real rig cycles: reduced cooling, then near failure)")],
    "startup": [("bar1", "1 broken rotor bar (real start-ups)"),
                ("bar2", "2 broken rotor bars (real start-ups)"),
                ("ring", "Damaged end ring (real start-ups)")],
    "prototype": [],            # live hardware: faults are staged by hand on the bench, not injected
}
STATUS_ORDER = ("FAULT", "WARNING", "HEALTHY", "UNKNOWN", "OFFLINE")


def _parse(ts):
    return datetime.fromisoformat(ts)


def is_online(timestamp, now=None, seconds=ONLINE_SECONDS):
    if not timestamp:
        return False
    now = now or datetime.utcnow()
    return (now - _parse(timestamp)) <= timedelta(seconds=seconds)


def machine_summary(machine, now=None):
    """Everything the Overview / Machines pages need to show for one machine."""
    mid = machine["id"]
    now = now or datetime.utcnow()
    readings = db_manager.latest_readings(mid)
    pred = db_manager.latest_prediction(mid)
    last_seen = max((r["timestamp"] for r in readings.values()), default=None)
    online = is_online(last_seen, now)

    limit_alarm = False
    for a in db_manager.list_alerts(machine_id=mid, status="new", limit=20):
        if a["sensor_type"] != "fusion" and is_online(a["timestamp"], now, LIMIT_ALARM_SECONDS):
            limit_alarm = True
            break

    if not online:
        status = "OFFLINE"
    elif pred is None:
        status = "UNKNOWN"
    else:
        status = pred["status"]
    if online and limit_alarm and status in ("HEALTHY", "UNKNOWN"):
        status = "WARNING"

    return {
        "id": mid, "name": machine["name"], "location": machine["location"],
        "description": machine["description"], "profile": machine["profile"],
        "fault_groups": [{"key": k, "label": l} for k, l in FAULT_GROUPS.get(machine["profile"], [])],
        "details": None if pred is None else pred.get("details"),
        "online": online, "last_seen": last_seen, "status": status,
        "fused": None if pred is None else pred["fused"],
        "scores": (None if pred is None or machine["profile"] != "fusion"
                   else {k: pred[k] for k in ("vibration", "thermal", "tension")}),
        "readings": readings,
        "new_alerts": db_manager.count_new_alerts(mid),
        "open_tasks": len([t for t in db_manager.list_tasks(machine_id=mid) if t["status"] != "done"]),
    }


def overview(now=None):
    machines = [machine_summary(m, now) for m in db_manager.list_machines()]
    counts = {s: 0 for s in STATUS_ORDER}
    for m in machines:
        counts[m["status"]] += 1
    tasks = db_manager.list_tasks()
    return {
        "total_machines": len(machines),
        "active_machines": sum(1 for m in machines if m["online"]),
        "status_counts": counts,
        "health_percent": (round(100 * counts["HEALTHY"] / len(machines)) if machines else 0),
        "new_alerts": db_manager.count_new_alerts(),
        "open_tasks": len([t for t in tasks if t["status"] != "done"]),
        "machines": machines,
    }


def check_task_update(username, role, task, fields):
    """Returns None if the user may apply 'fields' to 'task', otherwise an error text.
    admin/manager: any field. technician: only the status of a task assigned to them."""
    if auth.has_permission(role, "manage_tasks"):
        return None
    if role == "technician" and auth.has_permission(role, "update_task"):
        if task["assigned_to"] != username:
            return "A technician can only update tasks assigned to them."
        if set(fields) - {"status"}:
            return "A technician can only change the status of a task."
        return None
    return "Your role is not allowed to change tasks."
