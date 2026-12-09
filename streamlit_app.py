"""
streamlit_app.py - single entry point for Streamlit Community Cloud.

Starts the whole Basira / AIoT-10 stack inside one container (MQTT broker, API, listener,
sensor simulator) the first time the page is opened, then shows the normal dashboard.
Locally you can still use start_platform.bat; this file is only for the hosted demo.
"""
import os
import secrets
import shutil
import subprocess
import sys
import time
import urllib.request

import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
os.chdir(ROOT)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "app"))
os.environ.setdefault("AIOT_SECRET", secrets.token_hex(32))
os.environ.setdefault("AIOT_API", "http://127.0.0.1:8000")
os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")


def _api_up():
    try:
        urllib.request.urlopen(os.environ["AIOT_API"] + "/docs", timeout=2)
        return True
    except Exception:
        return False


def _spawn(args):
    return subprocess.Popen([sys.executable] + args, cwd=ROOT, env=os.environ.copy(),
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


@st.cache_resource(show_spinner="Starting the Basira platform (about 1 minute)...")
def start_stack():
    if _api_up():                                  # already running (page reload in the same container)
        return "already running"
    if shutil.which("mosquitto"):
        subprocess.Popen(["mosquitto", "-c", os.path.join(ROOT, "mosquitto.conf")],
                         stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    elif shutil.which("amqtt"):                    # local testing only
        subprocess.Popen(["amqtt"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    time.sleep(2)
    subprocess.run([sys.executable, "seed_demo.py"], cwd=ROOT, env=os.environ.copy(), check=False)
    _spawn(["-m", "uvicorn", "api.main:app", "--host", "127.0.0.1", "--port", "8000"])
    for _ in range(90):
        if _api_up():
            break
        time.sleep(1)
    _spawn(["communication/mqtt_subscriber.py"])
    _spawn(["edge/simulate_sensors.py", "--duration", "100000000"])
    return "started"


start_stack()
exec(compile(open(os.path.join(ROOT, "app", "platform_ui.py"), encoding="utf-8").read(),
             os.path.join(ROOT, "app", "platform_ui.py"), "exec"))
