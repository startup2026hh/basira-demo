"""
app/platform_ui.py - web interface of the AIoT-10 platform (Streamlit).

Run (the API must be running first):
    streamlit run app/platform_ui.py

Pages: Overview | Machines | Real-time monitoring | Alerts | Maintenance | Users & roles
Every page gets its data from the FastAPI backend (app/api_client.py); the menu and the
buttons depend on the role of the logged-in user.
"""

import os
import sys
import time
from datetime import date, datetime

import altair as alt
import pandas as pd
import streamlit as st

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import api_client  # noqa: E402
import auth  # noqa: E402  (only the role/permission table is used here)
import ui_helpers as ui  # noqa: E402

REFRESH_SECONDS = 3
st.set_page_config(page_title="AIoT-10 Platform", page_icon="🏭", layout="wide")


# ------------------------------------------------------------------ session
def client():
    return api_client.Client(st.session_state.get("token"))


def logout():
    for key in ("token", "user", "role"):
        st.session_state.pop(key, None)


def allowed(permission):
    return auth.has_permission(st.session_state.get("role"), permission)


def call(fn, *args, **kwargs):
    """Runs an API call. Shows the error and returns None if it fails; a 401 logs the user out."""
    try:
        return fn(*args, **kwargs)
    except api_client.ApiError as e:
        if e.status == 401:
            logout()
            st.rerun()
        st.error(e.detail)
        return None


def login_screen():
    st.title("🏭 AIoT-10 Platform")
    st.caption("Intelligent predictive maintenance of industrial machines (IoT + AI)")
    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in")
    if submitted:
        try:
            data = api_client.Client().login(username, password)
        except api_client.ApiError as e:
            st.error(e.detail)
        else:
            st.session_state.update(token=data["token"], user=data["username"], role=data["role"])
            st.rerun()
    st.stop()


if "token" not in st.session_state:
    login_screen()

# ------------------------------------------------------------------ sidebar
PAGES = ["📊 Overview", "🏭 Machines", "📡 Real-time monitoring", "🔔 Alerts",
         "🛠️ Maintenance"]
if allowed("manage_users"):
    PAGES.append("👥 Users & roles")

st.sidebar.title("🏭 AIoT-10")
st.sidebar.write(f"**{st.session_state['user']}** ({st.session_state['role']})")
page = st.sidebar.radio("Menu", PAGES, label_visibility="collapsed")
new_alerts = call(client().get, "/alerts/count")
if new_alerts and new_alerts["new"]:
    st.sidebar.warning(f"🔔 {new_alerts['new']} new alert(s) to acknowledge")
st.sidebar.button("Log out", on_click=logout)
st.sidebar.markdown("---")


# ------------------------------------------------------------------ shared pieces
def status_banner(summary):
    text = f"{ui.status_label(summary['status'])}"
    if summary["fused"] is not None:
        word = "fused fault probability" if summary.get("profile", "fusion") == "fusion" else "fault score"
        text += f" — {word} {summary['fused']:.2f}"
    if summary["status"] == "FAULT":
        st.error(text)
    elif summary["status"] == "WARNING":
        st.warning(text)
    elif summary["status"] == "HEALTHY":
        st.success(text)
    else:
        st.info(text)


def line_chart(df, y, title=None, domain=None, height=180):
    scale = alt.Scale(domain=domain) if domain else alt.Scale(zero=False)
    chart = (alt.Chart(df).mark_line()
             .encode(x=alt.X("n:Q", axis=None), y=alt.Y(f"{y}:Q", title=title, scale=scale))
             .properties(height=height))
    st.altair_chart(chart, use_container_width=True)


def bordered():
    try:
        return st.container(border=True)        # Streamlit 1.29+
    except TypeError:
        return st.container()


def machine_card(m):
    color = ui.STATUS_COLOR.get(m["status"], "#999")
    with bordered():
        st.markdown(f"**{m['name']}**  \n<span style='color:{color}'>● {m['status']}</span>"
                    f" &nbsp; <small>{m['location'] or ''}</small>", unsafe_allow_html=True)
        shown = ui.card_sensors(m)
        if shown:
            for col, (key, label, unit) in zip(st.columns(len(shown)), shown):
                col.metric(f"{label} ({unit})", ui.format_reading(m, key))
        else:
            st.caption("No data yet.")
        st.caption(f"🔔 {m['new_alerts']} new alert(s) · 🛠️ {m['open_tasks']} open task(s)")


# ------------------------------------------------------------------ pages
def page_overview():
    st.title("📊 Factory overview")
    box = st.empty()
    while True:
        data = call(client().get, "/overview")
        with box.container():
            if data:
                k = st.columns(5)
                k[0].metric("Total machines", data["total_machines"])
                k[1].metric("Active machines", data["active_machines"])
                k[2].metric("Factory health", f"{data['health_percent']} %")
                k[3].metric("New alerts", data["new_alerts"])
                k[4].metric("Open maintenance tasks", data["open_tasks"])
                counts = data["status_counts"]
                st.caption("  ·  ".join(f"{ui.STATUS_ICON[s]} {s.title()}: {counts[s]}" for s in counts))
                st.subheader("Machines")
                cols = st.columns(min(3, max(1, len(data["machines"]))))
                for i, m in enumerate(data["machines"]):
                    with cols[i % len(cols)]:
                        machine_card(m)
                st.subheader("Latest alerts")
                alerts = call(client().get, "/alerts", limit=8)
                if alerts:
                    df = pd.DataFrame(alerts)[["timestamp", "machine_id", "severity", "message", "status"]]
                    df["timestamp"] = df["timestamp"].str[:19].str.replace("T", " ")
                    st.dataframe(df, use_container_width=True, hide_index=True)
                else:
                    st.success("No alerts yet.")
        time.sleep(REFRESH_SECONDS)


def page_machines():
    st.title("🏭 Machines")
    machines = call(client().get, "/machines") or []
    if machines:
        df = pd.DataFrame([{"ID": m["id"], "Name": m["name"], "Location": m["location"],
                            "Status": ui.status_label(m["status"]),
                            "Last data": (m["last_seen"] or "never")[:19].replace("T", " "),
                            "New alerts": m["new_alerts"], "Open tasks": m["open_tasks"]}
                           for m in machines])
        st.dataframe(df, use_container_width=True, hide_index=True)

        st.subheader("Machine details")
        ids = [m["id"] for m in machines]
        chosen = st.selectbox("Machine", ids, format_func=lambda i: next(
            f"{m['name']} ({m['id']})" for m in machines if m["id"] == i))
        m = next(x for x in machines if x["id"] == chosen)
        status_banner(m)
        st.write(f"**Location:** {m['location'] or '—'}  \n**Description:** {m['description'] or '—'}")
        present = ui.present_sensors(m["readings"])
        if present:
            for col, (key, label, unit) in zip(st.columns(len(present)), present):
                col.metric(f"{label} ({unit})", ui.format_reading(m, key))
        st.caption(f"AI model: {ui.PROFILE_LABEL.get(m['profile'], m['profile'])}")
        if m["scores"]:
            s = m["scores"]
            st.write(f"AI scores — vibration **{s['vibration']:.2f}**, thermal **{s['thermal']:.2f}**, "
                     f"tension **{s['tension']:.2f}**")
        elif m.get("details"):
            st.write("AI scores — " + ", ".join(f"{k} **{v:.2f}**" for k, v in m["details"].items()))

        t1, t2 = st.tabs(["Maintenance history", "Alerts"])
        with t1:
            tasks = call(client().get, "/tasks", machine_id=chosen) or []
            if tasks:
                st.dataframe(pd.DataFrame(tasks)[["id", "title", "problem", "assigned_to", "status",
                                                 "due_date", "completed"]],
                             use_container_width=True, hide_index=True)
            else:
                st.info("No maintenance task for this machine.")
        with t2:
            alerts = call(client().get, "/alerts", machine_id=chosen, limit=50) or []
            if alerts:
                st.dataframe(pd.DataFrame(alerts)[["timestamp", "severity", "message", "status"]],
                             use_container_width=True, hide_index=True)
            else:
                st.info("No alert for this machine.")

        report = call(client().get, "/report", machine_id=chosen)
        if report:
            st.download_button("📄 Download maintenance report", data=report,
                               file_name=f"report_{chosen}_{datetime.now():%Y%m%d_%H%M%S}.html",
                               mime="text/html")

        if allowed("manage_machines"):
            with st.expander("✏️ Edit or delete this machine"):
                with st.form("edit_machine"):
                    name = st.text_input("Name", m["name"])
                    loc = st.text_input("Location", m["location"])
                    desc = st.text_input("Description", m["description"])
                    profiles = list(ui.PROFILE_LABEL)
                    prof = st.selectbox("AI model", profiles, index=profiles.index(m["profile"])
                                        if m["profile"] in profiles else 0,
                                        format_func=lambda p: ui.PROFILE_LABEL[p])
                    if st.form_submit_button("Save changes"):
                        if call(client().put, f"/machines/{chosen}",
                                {"name": name, "location": loc, "description": desc, "profile": prof}):
                            st.success("Saved.")
                            st.rerun()
                if st.button("🗑️ Delete this machine (history stays in the database)"):
                    if call(client().delete, f"/machines/{chosen}"):
                        st.rerun()
    else:
        st.info("No machine yet.")

    if allowed("manage_machines"):
        with st.expander("➕ Add a machine"):
            st.caption("Its sensors must publish to  factory/<id>/<sensor>  (temperature, current, "
                       "tension, humidity, vibration). A machine that sends data is also added "
                       "automatically.")
            with st.form("add_machine", clear_on_submit=True):
                mid = st.text_input("ID (letters, digits, - or _)")
                name = st.text_input("Name")
                loc = st.text_input("Location")
                desc = st.text_input("Description")
                prof = st.selectbox("AI model", list(ui.PROFILE_LABEL), format_func=lambda p: ui.PROFILE_LABEL[p])
                if st.form_submit_button("Add machine"):
                    if call(client().post, "/machines",
                            {"id": mid.strip(), "name": name.strip(), "location": loc, "description": desc,
                             "profile": prof}):
                        st.success("Machine added.")
                        st.rerun()


def set_fault(machine_id, group):
    call(client().post, f"/machines/{machine_id}/faults",
         {group: bool(st.session_state.get(f"inj_{machine_id}_{group}", False))})


ALL_FAULT_GROUPS = ("vibration", "thermal", "tension", "bar1", "bar2", "ring")


def reset_faults(machine_id):
    for g in ALL_FAULT_GROUPS:
        st.session_state[f"inj_{machine_id}_{g}"] = False
    call(client().post, f"/machines/{machine_id}/faults", {g: False for g in ALL_FAULT_GROUPS})


def page_realtime():
    st.title("📡 Real-time monitoring")
    machines = call(client().get, "/machines") or []
    if not machines:
        st.info("No machine yet.")
        return
    ids = [m["id"] for m in machines]
    chosen = st.sidebar.selectbox("Machine", ids, format_func=lambda i: next(
        f"{m['name']} ({m['id']})" for m in machines if m["id"] == i))

    if allowed("inject_faults"):
        st.sidebar.subheader("🧪 Fault injection (demo)")
        st.sidebar.caption("Replayed or simulated machines only. A real machine cannot be controlled.")
        groups = next(m["fault_groups"] for m in machines if m["id"] == chosen)
        for g in groups:
            st.sidebar.toggle(g["label"], key=f"inj_{chosen}_{g['key']}",
                              on_change=set_fault, args=(chosen, g["key"]))
        if groups:
            st.sidebar.button("Reset: all healthy", on_click=reset_faults, args=(chosen,))

    box = st.empty()
    while True:
        live = call(client().get, f"/machines/{chosen}/live", limit=100)
        summary = live["summary"] if live else None
        preds = live["predictions"] if live else []
        with box.container():
            if summary:
                st.subheader(f"{summary['name']} — AI machine health")
                status_banner(summary)
                if preds:
                    pdf = pd.DataFrame(preds)
                    last = pdf.iloc[-1]
                    details = last.get("details")
                    if isinstance(details, dict) and details:
                        for col, (k, v) in zip(st.columns(len(details)), details.items()):
                            col.metric(k, f"{v:.2f}")
                    else:
                        c1, c2, c3 = st.columns(3)
                        c1.metric("Vibration model", f"{last['vibration']:.2f}")
                        c2.metric("Thermal model", f"{last['thermal']:.2f}")
                        c3.metric("Tension model", f"{last['tension']:.2f}")
                    pdf["n"] = range(len(pdf))
                    line_chart(pdf, "fused", "fault probability", domain=[0, 1], height=200)
                else:
                    st.info("Waiting for the first AI prediction (needs ~50 seconds of readings).")

                st.subheader("Sensors")
                present = [r for r in ui.SENSOR_INFO if live["readings"].get(r[0])]
                for start in range(0, max(len(present), 1), 4):
                  chunk = present[start:start + 4]
                  for col, (key, label, unit) in zip(st.columns(max(len(chunk), 1)), chunk):
                    rows = live["readings"].get(key, [])
                    with col:
                        if rows:
                            df = pd.DataFrame(rows)
                            out = bool(df.iloc[-1]["is_anomaly"])
                            ai_only = (summary.get("profile") == "startup" or
                                       (summary.get("profile") == "prototype" and key.startswith("vibration")))
                            if ai_only:
                                # no limit rule for these values: the fault is only visible to the AI
                                st.metric(f"{label} ({unit})", ui.value_text(key, df.iloc[-1]['value']),
                                          delta="judged by the AI", delta_color="off")
                            else:
                                st.metric(f"{label} ({unit})", ui.value_text(key, df.iloc[-1]['value']),
                                          delta="⚠️ out of range" if out else "in range",
                                          delta_color="inverse" if out else "normal")
                            df["n"] = range(len(df))
                            line_chart(df, "value")
                        else:
                            st.info(f"Waiting for {label.lower()} data...")
                if not present:
                    st.info("Waiting for sensor data...")
                if "humidity" in live["readings"] and live["readings"]["humidity"]:
                    st.caption("Humidity is monitored by a safety limit (no AI model).")
                if summary.get("profile") == "prototype":
                    st.caption("Machine 4 is our live lab prototype (not a replay). Vibration is judged by the AI "
                               "model; supply voltage, temperature and humidity by safety limits. The current "
                               "sensor (ACS712) is shown but NOT used: it was not reliable at this motor's "
                               "current. The AI pauses while the motor is off (supply below 5 V). Faults are "
                               "staged by hand on the bench.")
                if summary.get("profile") == "startup":
                    st.caption("A start-up fault (broken bar, damaged ring) does not change the voltage, "
                               "peak current or duration enough for a simple limit. It is visible in the "
                               "frequency content of the start-up current, which only the AI model analyses.")
        time.sleep(REFRESH_SECONDS)


def page_alerts():
    st.title("🔔 Alerts & notifications")
    machines = call(client().get, "/machines") or []
    f1, f2, f3 = st.columns(3)
    machine = f1.selectbox("Machine", ["All"] + [m["id"] for m in machines])
    status = f2.selectbox("Status", ["All", "new", "acknowledged"])
    severity = f3.selectbox("Severity", ["All", "critical", "warning"])
    alerts = call(client().get, "/alerts",
                  machine_id=None if machine == "All" else machine,
                  status=None if status == "All" else status,
                  severity=None if severity == "All" else severity, limit=200) or []
    if not alerts:
        st.success("No alert matches these filters.")
        return
    df = pd.DataFrame(alerts)
    df["timestamp"] = df["timestamp"].str[:19].str.replace("T", " ")
    st.dataframe(df[["id", "timestamp", "machine_id", "sensor_type", "severity", "message", "status",
                     "acknowledged_by"]], use_container_width=True, hide_index=True)

    if allowed("ack_alert"):
        st.subheader("Acknowledge")
        if st.button("✅ Acknowledge ALL new alerts" + ("" if machine == "All" else f" of {machine}")):
            res = call(client().post, "/alerts/acknowledge-all" +
                       ("" if machine == "All" else f"?machine_id={machine}"))
            if res is not None:
                st.success(f"{res['acknowledged']} alert(s) acknowledged.")
                st.rerun()
        open_ids = [a["id"] for a in alerts if a["status"] == "new"]
        if open_ids:
            c1, c2 = st.columns([3, 1])
            chosen = c1.selectbox("Alert", open_ids, format_func=lambda i: next(
                f"#{a['id']} {a['machine_id']} — {a['message'][:70]}" for a in alerts if a["id"] == i))
            c2.write("")
            if c2.button("✅ Acknowledge"):
                if call(client().post, f"/alerts/{chosen}/acknowledge"):
                    st.rerun()
            if allowed("manage_tasks"):
                with st.expander("🛠️ Create a maintenance task from this alert"):
                    alert = next(a for a in alerts if a["id"] == chosen)
                    technicians = [u["username"] for u in (call(client().get, "/users") or [])
                                   if u["role"] == "technician"]
                    with st.form("task_from_alert"):
                        title = st.text_input("Title", f"Inspect {alert['machine_id']}")
                        problem = st.text_area("Problem", alert["message"])
                        who = st.selectbox("Assign to", [""] + technicians)
                        due = st.date_input("Due date", date.today())
                        if st.form_submit_button("Create task"):
                            if call(client().post, "/tasks",
                                    {"machine_id": alert["machine_id"], "title": title, "problem": problem,
                                     "assigned_to": who, "due_date": due.isoformat(),
                                     "alert_id": alert["id"]}):
                                st.success("Task created (see Maintenance).")
        else:
            st.success("Everything shown here is acknowledged.")


def page_maintenance():
    st.title("🛠️ Maintenance management")
    machines = call(client().get, "/machines") or []
    users = call(client().get, "/users") or []
    technicians = [u["username"] for u in users if u["role"] == "technician"]
    tab_list, tab_cal, tab_hist = st.tabs(["Tasks", "Calendar", "History"])

    with tab_list:
        mine = st.checkbox("Only my tasks") if st.session_state["role"] == "technician" else False
        tasks = call(client().get, "/tasks",
                     assigned_to=st.session_state["user"] if mine else None) or []
        todo = [t for t in tasks if t["status"] != "done"]
        if todo:
            df = pd.DataFrame(todo)[["id", "machine_id", "title", "problem", "assigned_to", "status",
                                     "due_date"]]
            st.dataframe(df, use_container_width=True, hide_index=True)
            if allowed("update_task"):
                st.subheader("Update a task")
                c1, c2, c3 = st.columns([3, 2, 1])
                tid = c1.selectbox("Task", [t["id"] for t in todo], format_func=lambda i: next(
                    f"#{t['id']} {t['machine_id']} — {t['title']}" for t in todo if t["id"] == i))
                new_status = c2.selectbox("New status", list(ui.TASK_STATUS_LABEL),
                                          format_func=ui.TASK_STATUS_LABEL.get)
                c3.write("")
                if c3.button("Save status"):
                    if call(client().put, f"/tasks/{tid}", {"status": new_status}):
                        st.rerun()
                if allowed("manage_tasks"):
                    with st.expander("Change assignment / delete"):
                        who = st.selectbox("Assign to", [""] + technicians, key="reassign")
                        if st.button("Assign"):
                            if call(client().put, f"/tasks/{tid}", {"assigned_to": who}):
                                st.rerun()
                        if st.button("🗑️ Delete this task"):
                            if call(client().delete, f"/tasks/{tid}"):
                                st.rerun()
        else:
            st.success("No open task.")

        if allowed("manage_tasks") and machines:
            with st.expander("➕ New maintenance task"):
                with st.form("new_task", clear_on_submit=True):
                    mid = st.selectbox("Machine", [m["id"] for m in machines])
                    title = st.text_input("Title")
                    problem = st.text_area("Problem")
                    who = st.selectbox("Assigned technician", [""] + technicians)
                    due = st.date_input("Due date", date.today())
                    if st.form_submit_button("Create task"):
                        if call(client().post, "/tasks", {"machine_id": mid, "title": title,
                                                          "problem": problem, "assigned_to": who,
                                                          "due_date": due.isoformat()}):
                            st.success("Task created.")
                            st.rerun()

    with tab_cal:
        today = date.today()
        year, month = st.session_state.get("cal", (today.year, today.month))
        b1, b2, b3 = st.columns([1, 1, 6])
        if b1.button("◀"):
            st.session_state["cal"] = ui.shift_month(year, month, -1)
            st.rerun()
        if b2.button("▶"):
            st.session_state["cal"] = ui.shift_month(year, month, 1)
            st.rerun()
        b3.subheader(f"{date(year, month, 1):%B %Y}")
        all_tasks = call(client().get, "/tasks") or []
        st.markdown(ui.calendar_html(year, month, all_tasks), unsafe_allow_html=True)

    with tab_hist:
        done = [t for t in (call(client().get, "/tasks", status="done") or [])]
        if done:
            df = pd.DataFrame(done)[["id", "machine_id", "title", "problem", "assigned_to", "due_date",
                                     "completed"]]
            df["completed"] = df["completed"].str[:19].str.replace("T", " ")
            st.dataframe(df, use_container_width=True, hide_index=True)
        else:
            st.info("No completed task yet.")


def page_users():
    st.title("👥 Users & roles")
    users = call(client().get, "/users") or []
    if users:
        st.dataframe(pd.DataFrame(users), use_container_width=True, hide_index=True)
    with st.expander("What can each role do?"):
        for role, text in ui.ROLE_HELP.items():
            st.write(f"**{role}** — {text}")

    st.subheader("Add a user")
    with st.form("add_user", clear_on_submit=True):
        name = st.text_input("Username")
        pw = st.text_input("Password (6+ characters)", type="password")
        role = st.selectbox("Role", list(auth.ROLES), index=len(auth.ROLES) - 1)
        if st.form_submit_button("Create user"):
            if call(client().post, "/users", {"username": name.strip(), "password": pw, "role": role}):
                st.success("User created.")
                st.rerun()

    if users:
        st.subheader("Change a role or delete a user")
        c1, c2, c3 = st.columns([2, 2, 1])
        target = c1.selectbox("User", [u["username"] for u in users])
        new_role = c2.selectbox("New role", list(auth.ROLES))
        c3.write("")
        if c3.button("Apply role"):
            if call(client().put, f"/users/{target}/role", {"role": new_role}):
                st.rerun()
        if st.button(f"🗑️ Delete user '{target}'"):
            if call(client().delete, f"/users/{target}"):
                st.rerun()


{
    "📊 Overview": page_overview,
    "🏭 Machines": page_machines,
    "📡 Real-time monitoring": page_realtime,
    "🔔 Alerts": page_alerts,
    "🛠️ Maintenance": page_maintenance,
    "👥 Users & roles": page_users,
}[page]()
