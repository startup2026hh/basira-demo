"""
app/ui_helpers.py - small pure functions used by the Streamlit pages (testable without Streamlit).
"""

import calendar
import html
from datetime import date

STATUS_ICON = {"HEALTHY": "🟢", "WARNING": "🟠", "FAULT": "🔴", "OFFLINE": "⚫", "UNKNOWN": "⚪"}
STATUS_COLOR = {"HEALTHY": "#2e9e5b", "WARNING": "#e8a317", "FAULT": "#d64545",
                "OFFLINE": "#7a7a7a", "UNKNOWN": "#9aa0a6"}
SENSOR_INFO = [("vibration", "Vibration", "g RMS"), ("temperature", "Temperature", "°C"),
               ("current", "Current", "A"), ("tension", "Voltage", "V"),
               ("humidity", "Humidity", "%"),
               ("temperature2", "Temperature 2", "°C"), ("temperature3", "Temperature 3", "°C"),
               ("temperature4", "Temperature 4", "°C"), ("power", "Motor power", "W"),
               ("vibration_mms", "Vibration", "mm/s"),
               ("startup_peak", "Start-up peak current", "A"),
               ("startup_duration", "Start-up duration", "s"),
               ("startup_current", "Start-up current RMS", "A"),
               ("vibration_rms", "Vibration RMS (all bands)", "g"),
               ("vibration_low", "Vibration low band (<9 Hz)", "g"),
               ("vibration_mid", "Vibration mid band (9-40 Hz)", "g"),
               ("vibration_high", "Vibration high band (>40 Hz)", "g"),
               ("vibration_peak", "Vibration peak", "g")]
CARD_ORDER = ("temperature", "tension", "humidity", "power", "current", "startup_peak", "vibration_mms",
              "vibration", "startup_duration")
PROFILE_LABEL = {"fusion": "Fusion of 3 models (vibration CNN, thermal LSTM, voltage CNN)",
                 "hydraulic": "Cooler-condition classifier (real hydraulic-rig data)",
                 "startup": "Start-up current classifier (real induction-motor start-ups)",
                 "prototype": "Vibration-band classifier on the live lab prototype "
                              "(normal / mechanical fault / overload)"}
TASK_STATUS_LABEL = {"open": "Open", "in_progress": "In progress", "done": "Done"}
ROLE_HELP = {
    "admin": "Everything: machines, users, tasks, alerts.",
    "manager": "Alerts, create/assign tasks, demo faults.",
    "technician": "Acknowledge alerts, update the status of his own tasks.",
    "viewer": "Read only.",
}


def status_label(status):
    return f"{STATUS_ICON.get(status, '⚪')} {status}"


def sensor_label(key):
    for k, label, unit in SENSOR_INFO:
        if k == key:
            return label, unit
    return key, ""


def present_sensors(readings):
    """SENSOR_INFO rows for which the machine has data (readings = dict sensor -> latest)."""
    return [row for row in SENSOR_INFO if row[0] in readings]


def card_sensors(summary, n=3):
    """The (up to) n sensors shown on a machine card: the first available in CARD_ORDER."""
    have = summary.get("readings", {})
    return [(k,) + sensor_label(k) for k in CARD_ORDER if k in have][:n]


SMALL_VALUE_SENSORS = ("vibration_rms", "vibration_low", "vibration_mid", "vibration_high", "vibration_peak")


def value_text(sensor, value):
    """'45.20'; the vibration bands of Machine 4 are small numbers (0.0013 g), so they get 4 decimals."""
    return f"{value:.4f}" if sensor in SMALL_VALUE_SENSORS else f"{value:.2f}"


def format_reading(summary, sensor):
    """'45.20' or '—' for the latest value of a sensor in a machine summary."""
    r = summary.get("readings", {}).get(sensor)
    return "—" if r is None else value_text(sensor, r["value"])


def month_grid(year, month, tasks):
    """Weeks of the month: [[(day_number or 0, [tasks due that day]), ...7 entries], ...]."""
    by_day = {}
    for t in tasks:
        d = t.get("due_date") or ""
        try:
            y, m, dd = (int(x) for x in d.split("-"))
        except ValueError:
            continue
        if (y, m) == (year, month):
            by_day.setdefault(dd, []).append(t)
    weeks = []
    for week in calendar.Calendar(firstweekday=0).monthdayscalendar(year, month):
        weeks.append([(d, by_day.get(d, []) if d else []) for d in week])
    return weeks


def calendar_html(year, month, tasks, today=None):
    """HTML table of the month; every text coming from the database is escaped."""
    today = today or date.today()
    head = "".join(f"<th>{d}</th>" for d in ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"))
    rows = ""
    for week in month_grid(year, month, tasks):
        cells = ""
        for day, day_tasks in week:
            if day == 0:
                cells += "<td class='empty'></td>"
                continue
            is_today = (year, month, day) == (today.year, today.month, today.day)
            items = "".join(
                f"<div class='t {html.escape(t['status'])}'>{html.escape(t['machine_id'])}: "
                f"{html.escape(t['title'])}</div>" for t in day_tasks)
            cells += f"<td class='{'today' if is_today else ''}'><b>{day}</b>{items}</td>"
        rows += f"<tr>{cells}</tr>"
    css = ("<style>.cal{border-collapse:collapse;width:100%;table-layout:fixed}"
           ".cal th,.cal td{border:1px solid #8884;padding:4px;vertical-align:top;height:80px;"
           "font-size:12px}.cal td.today{background:#2e9e5b22}.cal td.empty{background:#8881}"
           ".cal .t{margin-top:3px;padding:2px 4px;border-radius:4px;background:#e8a31733}"
           ".cal .t.done{background:#2e9e5b33;text-decoration:line-through}"
           ".cal .t.in_progress{background:#3b82f633}</style>")
    return f"{css}<table class='cal'><tr>{head}</tr>{rows}</table>"


def shift_month(year, month, delta):
    index = year * 12 + (month - 1) + delta
    return index // 12, index % 12 + 1
