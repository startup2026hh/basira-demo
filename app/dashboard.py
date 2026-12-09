"""
app/dashboard.py
Real-time monitoring dashboard. Run with:
    streamlit run app/dashboard.py
Shows the AI machine-health status (3 models + fusion), the 4 raw sensors, and alerts.
"""

import os
import sys
import time

import altair as alt
import pandas as pd
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from database import db_manager
import auth
import make_report
from datetime import datetime

st.set_page_config(page_title="AIoT-10 Predictive Maintenance", page_icon="🏭", layout="wide")
auth.require_login()   # nothing below is shown until the user logs in
st.title("🏭 AIoT-10: Intelligent Predictive Maintenance")
st.caption("Multimodal monitoring of an industrial machine with IoT sensors and AI "
           "(vibration, temperature, current, voltage)")

REFRESH_SECONDS = 3
SENSORS = [("vibration", "g RMS"), ("temperature", "°C"), ("current", "A"), ("tension", "V")]

db_manager.init_db()

# ---- Maintenance report button (sidebar, outside the refresh loop) ----
if st.sidebar.button("📄 Generate maintenance report"):
    st.session_state["report_html"] = make_report.build_html()
    st.session_state["report_name"] = datetime.now().strftime("maintenance_report_%Y%m%d_%H%M%S.html")
if "report_html" in st.session_state:
    st.sidebar.download_button("⬇️ Download report", data=st.session_state["report_html"],
                               file_name=st.session_state["report_name"], mime="text/html")

# ---- Fault injection panel (sidebar, outside the refresh loop) ----
CONTROL_TOPIC = "factory/machine1/control"


def publish_faults():
    import json
    from paho.mqtt import publish
    payload = {"vibration": st.session_state.get("inj_vib", False),
               "thermal": st.session_state.get("inj_thermal", False),
               "tension": st.session_state.get("inj_tension", False)}
    try:
        publish.single(CONTROL_TOPIC, json.dumps(payload), hostname="localhost", port=1883)
        st.session_state["inj_error"] = None
    except Exception as e:
        st.session_state["inj_error"] = str(e)


def reset_faults():
    for key in ("inj_vib", "inj_thermal", "inj_tension"):
        st.session_state[key] = False
    publish_faults()


st.sidebar.markdown("---")
st.sidebar.subheader("🧪 Fault injection (demo)")
st.sidebar.toggle("Bearing fault (vibration)", key="inj_vib", on_change=publish_faults)
st.sidebar.toggle("Overheating (temperature + current)", key="inj_thermal", on_change=publish_faults)
st.sidebar.toggle("Voltage faults (tension)", key="inj_tension", on_change=publish_faults)
st.sidebar.button("Reset: all healthy", on_click=reset_faults)
if st.session_state.get("inj_error"):
    st.sidebar.error("Could not reach the broker: " + st.session_state["inj_error"])

placeholder = st.empty()

while True:
    with placeholder.container():
        # ---------------- AI machine health ----------------
        st.subheader("🧠 AI machine health")
        preds = db_manager.get_recent_predictions(limit=100)
        if preds:
            pdf = pd.DataFrame(preds, columns=["timestamp", "vibration", "thermal", "tension", "fused", "status"])
            last = pdf.iloc[-1]
            text = f"{last['status']} — fused fault probability {last['fused']:.2f}"
            if last["status"] == "FAULT":
                st.error(text)
            elif last["status"] == "WARNING":
                st.warning(text)
            else:
                st.success(text)

            c1, c2, c3 = st.columns(3)
            c1.metric("Vibration model", f"{last['vibration']:.2f}")
            c2.metric("Thermal model", f"{last['thermal']:.2f}")
            c3.metric("Tension model", f"{last['tension']:.2f}")

            pdf["n"] = range(len(pdf))
            chart = (alt.Chart(pdf).mark_line()
                     .encode(x=alt.X("n:Q", axis=None),
                             y=alt.Y("fused:Q", title="fault probability",
                                     scale=alt.Scale(domain=[0, 1])))
                     .properties(height=200))
            st.altair_chart(chart, use_container_width=True)
        else:
            st.info("Waiting for the first AI prediction (the models need ~50 seconds of readings).")

        # ---------------- Raw sensors ----------------
        st.subheader("📟 Raw sensors")
        columns = st.columns(len(SENSORS))
        for col, (sensor_type, unit) in zip(columns, SENSORS):
            rows = db_manager.get_recent_readings(sensor_type, limit=100)
            with col:
                if rows:
                    df = pd.DataFrame(rows, columns=["timestamp", "value", "is_anomaly"])
                    last_value = df.iloc[-1]["value"]
                    out = bool(df.iloc[-1]["is_anomaly"])
                    st.metric(label=f"{sensor_type.capitalize()} ({unit})",
                              value=f"{last_value:.2f}",
                              delta="⚠️ out of range" if out else "in range",
                              delta_color="inverse" if out else "normal")
                    df["n"] = range(len(df))
                    chart = (alt.Chart(df).mark_line()
                             .encode(x=alt.X("n:Q", axis=None),
                                     y=alt.Y("value:Q", title=None, scale=alt.Scale(zero=False)))
                             .properties(height=200))
                    st.altair_chart(chart, use_container_width=True)
                else:
                    st.info(f"Waiting for {sensor_type} data...")

        # ---------------- Alerts ----------------
        st.subheader("🔔 Recent alerts")
        alerts = db_manager.get_recent_alerts(limit=10)
        if alerts:
            st.dataframe(pd.DataFrame(alerts, columns=["timestamp", "sensor_type", "message", "severity"]),
                         use_container_width=True)
        else:
            st.success("No alerts yet — machine is healthy.")

    time.sleep(REFRESH_SECONDS)
