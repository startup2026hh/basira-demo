"""
api/main.py - REST backend of the AIoT-10 platform.

Start (from the project folder):
    python -m uvicorn api.main:app --port 8000
Interactive documentation (try every endpoint in the browser):
    http://localhost:8000/docs

Every endpoint except /health and /login needs a token:  Authorization: Bearer <token>
The role of the user decides what is allowed (see auth.PERMISSIONS).
"""

import json
import os
import re
import sys
import time
from typing import Optional

from fastapi import Depends, FastAPI, Header, HTTPException, Query
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "app")))
from database import db_manager  # noqa: E402
import auth  # noqa: E402
from api import logic  # noqa: E402

app = FastAPI(title="AIoT-10 Predictive Maintenance API", version="1.0")
db_manager.init_db()

MQTT_HOST = os.environ.get("MQTT_HOST", "127.0.0.1")
MQTT_PORT = int(os.environ.get("MQTT_PORT", "1883"))
MQTT_ROOT = os.environ.get("MQTT_ROOT", "factory")
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,32}$")
USER_RE = re.compile(r"^[A-Za-z0-9_.-]{2,32}$")


# ---------------------------------------------------------------- security
class User(BaseModel):
    username: str
    role: str


def current_user(authorization: Optional[str] = Header(default=None)):
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Missing token")
    result = auth.verify_token(authorization[7:].strip())
    if result is None:
        raise HTTPException(401, "Invalid or expired token")
    return User(username=result[0], role=result[1])


def need(permission):
    def checker(user: User = Depends(current_user)):
        if not auth.has_permission(user.role, permission):
            raise HTTPException(403, f"Your role ({user.role}) is not allowed to do this")
        return user
    return checker


def _machine_or_404(machine_id):
    m = db_manager.get_machine(machine_id)
    if m is None:
        raise HTTPException(404, "Machine not found")
    return m


# ----------------------------------------------------------------- models
class LoginIn(BaseModel):
    username: str
    password: str


class MachineIn(BaseModel):
    id: str
    profile: str = "fusion"
    name: str = Field(min_length=1, max_length=60)
    location: str = Field(default="", max_length=60)
    description: str = Field(default="", max_length=200)


class MachineUpdate(BaseModel):
    profile: Optional[str] = None
    name: Optional[str] = Field(default=None, min_length=1, max_length=60)
    location: Optional[str] = Field(default=None, max_length=60)
    description: Optional[str] = Field(default=None, max_length=200)


class TaskIn(BaseModel):
    machine_id: str
    title: str = Field(min_length=1, max_length=120)
    problem: str = Field(default="", max_length=500)
    assigned_to: str = ""
    due_date: str = Field(default="", max_length=10)        # YYYY-MM-DD
    alert_id: Optional[int] = None


class TaskUpdate(BaseModel):
    title: Optional[str] = Field(default=None, min_length=1, max_length=120)
    problem: Optional[str] = Field(default=None, max_length=500)
    assigned_to: Optional[str] = None
    status: Optional[str] = None
    due_date: Optional[str] = Field(default=None, max_length=10)


class UserIn(BaseModel):
    username: str
    password: str = Field(min_length=6, max_length=100)
    role: str


class RoleIn(BaseModel):
    role: str


class FaultsIn(BaseModel):
    vibration: Optional[bool] = None
    thermal: Optional[bool] = None
    tension: Optional[bool] = None
    bar1: Optional[bool] = None        # start-up profile (Machine 2)
    bar2: Optional[bool] = None
    ring: Optional[bool] = None


def _valid_date(text):
    if not text:
        return True
    try:
        time.strptime(text, "%Y-%m-%d")
        return True
    except ValueError:
        return False


# ------------------------------------------------------------- public routes
@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/login")
def login(body: LoginIn):
    if not auth.check_login(body.username, body.password):
        time.sleep(1)                                   # slows down password guessing
        raise HTTPException(401, "Wrong username or password")
    return {"token": auth.make_token(body.username), "username": body.username,
            "role": auth.get_role(body.username)}


@app.get("/me")
def me(user: User = Depends(current_user)):
    return user


# ---------------------------------------------------------------- overview
@app.get("/overview")
def overview(user: User = Depends(current_user)):
    return logic.overview()


# ---------------------------------------------------------------- machines
@app.get("/machines")
def machines(user: User = Depends(current_user)):
    return [logic.machine_summary(m) for m in db_manager.list_machines()]


@app.get("/machines/{machine_id}")
def machine(machine_id: str, user: User = Depends(current_user)):
    return logic.machine_summary(_machine_or_404(machine_id))


@app.post("/machines", status_code=201)
def create_machine(body: MachineIn, user: User = Depends(need("manage_machines"))):
    if not ID_RE.match(body.id):
        raise HTTPException(422, "Machine id: 1-32 letters, digits, - or _")
    if body.profile not in db_manager.PROFILES:
        raise HTTPException(422, f"profile must be one of {db_manager.PROFILES}")
    if not db_manager.add_machine(body.id, body.name, body.location, body.description, body.profile):
        raise HTTPException(409, "A machine with this id already exists")
    return db_manager.get_machine(body.id)


@app.put("/machines/{machine_id}")
def edit_machine(machine_id: str, body: MachineUpdate, user: User = Depends(need("manage_machines"))):
    _machine_or_404(machine_id)
    if body.profile is not None and body.profile not in db_manager.PROFILES:
        raise HTTPException(422, f"profile must be one of {db_manager.PROFILES}")
    db_manager.update_machine(machine_id, body.name, body.location, body.description, body.profile)
    return db_manager.get_machine(machine_id)


@app.delete("/machines/{machine_id}")
def remove_machine(machine_id: str, user: User = Depends(need("manage_machines"))):
    _machine_or_404(machine_id)
    db_manager.delete_machine(machine_id)
    return {"deleted": machine_id}


@app.get("/machines/{machine_id}/readings")
def readings(machine_id: str, sensor: str = Query(...), limit: int = Query(100, ge=1, le=5000),
             user: User = Depends(current_user)):
    _machine_or_404(machine_id)
    if sensor not in logic.SENSORS:
        raise HTTPException(422, f"sensor must be one of {logic.SENSORS}")
    rows = db_manager.get_recent_readings(sensor, limit=limit, machine_id=machine_id)
    return [{"timestamp": t, "value": v, "is_anomaly": bool(a)} for t, v, a in rows]


@app.get("/machines/{machine_id}/predictions")
def predictions(machine_id: str, limit: int = Query(100, ge=1, le=5000),
                user: User = Depends(current_user)):
    _machine_or_404(machine_id)
    return db_manager.get_predictions_full(limit=limit, machine_id=machine_id)


@app.get("/machines/{machine_id}/live")
def live(machine_id: str, limit: int = Query(100, ge=1, le=1000), user: User = Depends(current_user)):
    """Everything the real-time page needs in ONE request: summary, predictions, all sensor series."""
    m = _machine_or_404(machine_id)
    series = {s: [{"timestamp": t, "value": v, "is_anomaly": bool(a)}
                  for t, v, a in db_manager.get_recent_readings(s, limit=limit, machine_id=machine_id)]
              for s in logic.SENSORS}
    preds = db_manager.get_predictions_full(limit=limit, machine_id=machine_id)
    return {"summary": logic.machine_summary(m), "predictions": preds, "readings": series}


@app.post("/machines/{machine_id}/faults")
def inject_faults(machine_id: str, body: FaultsIn, user: User = Depends(need("inject_faults"))):
    """Demo only: asks the simulator to start/stop faults on this machine (MQTT control message)."""
    _machine_or_404(machine_id)
    payload = {k: v for k, v in body.model_dump().items() if v is not None}
    try:
        from paho.mqtt import publish
        publish.single(f"{MQTT_ROOT}/{machine_id}/control", json.dumps(payload),
                       hostname=MQTT_HOST, port=MQTT_PORT)
    except Exception as e:
        raise HTTPException(503, f"Could not reach the MQTT broker: {e}")
    return {"sent": payload}


# ------------------------------------------------------------------ alerts
@app.get("/alerts")
def alerts(machine_id: Optional[str] = None, status: Optional[str] = None,
           severity: Optional[str] = None, limit: int = Query(100, ge=1, le=1000),
           user: User = Depends(current_user)):
    return db_manager.list_alerts(machine_id, status, severity, limit)


@app.get("/alerts/count")
def alerts_count(user: User = Depends(current_user)):
    return {"new": db_manager.count_new_alerts()}


@app.post("/alerts/acknowledge-all")
def acknowledge_all(machine_id: Optional[str] = None, user: User = Depends(need("ack_alert"))):
    return {"acknowledged": db_manager.acknowledge_all(user.username, machine_id or None)}


@app.post("/alerts/{alert_id}/acknowledge")
def acknowledge(alert_id: int, user: User = Depends(need("ack_alert"))):
    if not db_manager.acknowledge_alert(alert_id, user.username):
        raise HTTPException(404, "Alert not found")
    return db_manager.get_alert(alert_id)


# ------------------------------------------------------------------- tasks
@app.get("/tasks")
def tasks(machine_id: Optional[str] = None, status: Optional[str] = None,
          assigned_to: Optional[str] = None, user: User = Depends(current_user)):
    return db_manager.list_tasks(machine_id, status, assigned_to)


@app.post("/tasks", status_code=201)
def create_task(body: TaskIn, user: User = Depends(need("manage_tasks"))):
    _machine_or_404(body.machine_id)
    if not _valid_date(body.due_date):
        raise HTTPException(422, "due_date must look like 2026-12-31")
    if body.assigned_to and auth.get_role(body.assigned_to) is None:
        raise HTTPException(422, "assigned_to: this user does not exist")
    task_id = db_manager.add_task(body.machine_id, body.title, body.problem, body.assigned_to,
                                  body.due_date, user.username, body.alert_id)
    return db_manager.get_task(task_id)


@app.put("/tasks/{task_id}")
def edit_task(task_id: int, body: TaskUpdate, user: User = Depends(need("update_task"))):
    task = db_manager.get_task(task_id)
    if task is None:
        raise HTTPException(404, "Task not found")
    fields = {k: v for k, v in body.model_dump().items() if v is not None}
    if not fields:
        raise HTTPException(422, "Nothing to change")
    error = logic.check_task_update(user.username, user.role, task, fields)
    if error:
        raise HTTPException(403, error)
    if "status" in fields and fields["status"] not in db_manager.TASK_STATUSES:
        raise HTTPException(422, f"status must be one of {db_manager.TASK_STATUSES}")
    if "due_date" in fields and not _valid_date(fields["due_date"]):
        raise HTTPException(422, "due_date must look like 2026-12-31")
    if fields.get("assigned_to") and auth.get_role(fields["assigned_to"]) is None:
        raise HTTPException(422, "assigned_to: this user does not exist")
    db_manager.update_task(task_id, **fields)
    return db_manager.get_task(task_id)


@app.delete("/tasks/{task_id}")
def remove_task(task_id: int, user: User = Depends(need("manage_tasks"))):
    if not db_manager.delete_task(task_id):
        raise HTTPException(404, "Task not found")
    return {"deleted": task_id}


# ------------------------------------------------------------------- users
@app.get("/users")
def users(user: User = Depends(current_user)):
    """Admins see the full list; everyone else gets the technicians' names only (to assign tasks)."""
    everyone = auth.list_users()
    if auth.has_permission(user.role, "manage_users"):
        return everyone
    return [u for u in everyone if u["role"] in ("technician", "manager", "admin")]


@app.post("/users", status_code=201)
def create_user(body: UserIn, user: User = Depends(need("manage_users"))):
    if not USER_RE.match(body.username):
        raise HTTPException(422, "Username: 2-32 letters, digits, . - or _")
    if body.role not in auth.ROLES:
        raise HTTPException(422, f"role must be one of {auth.ROLES}")
    if auth.get_role(body.username) is not None:
        raise HTTPException(409, "This username already exists")
    auth.save_user(body.username, body.password, body.role)
    return {"username": body.username, "role": body.role}


@app.put("/users/{username}/role")
def change_role(username: str, body: RoleIn, user: User = Depends(need("manage_users"))):
    if auth.get_role(username) is None:
        raise HTTPException(404, "User not found")
    if not auth.set_role(username, body.role):
        raise HTTPException(409, "Invalid role, or this is the last admin")
    return {"username": username, "role": body.role}


@app.delete("/users/{username}")
def remove_user(username: str, user: User = Depends(need("manage_users"))):
    if username == user.username:
        raise HTTPException(409, "You cannot delete your own account")
    if auth.get_role(username) is None:
        raise HTTPException(404, "User not found")
    if not auth.delete_user(username):
        raise HTTPException(409, "This is the last admin")
    return {"deleted": username}


# ------------------------------------------------------------------ report
@app.get("/report", response_class=HTMLResponse)
def report(machine_id: str = "machine1", user: User = Depends(current_user)):
    import make_report
    _machine_or_404(machine_id)
    return make_report.build_html(machine_id)
