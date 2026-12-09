r"""
ai_models/measure_timing.py

Timing measurements for chapter 4 (requirements NFR9, NFR10, NFR11).

Three parts, run one at a time:

    python ai_models\measure_timing.py inference   (NFR9: AI time per window, target < 200 ms)
    python ai_models\measure_timing.py profiles    (NFR9: the same for the models of Machines 2 and 3)
    python ai_models\measure_timing.py dashboard   (NFR11: dashboard data loading, target < 2 s)
    python ai_models\measure_timing.py page        (NFR11: real page load in a hidden browser, target < 2 s)
    python ai_models\measure_timing.py alert       (NFR10: fault -> alert time, target < 10 s)

"inference" and "dashboard" run alone. "alert" needs the whole platform running
(start_platform.bat) and a finished 50 s warm-up.

Every part prints a small result block and appends it to reports\timing_results.txt.
"""

import json
import os
import sys
import time
from datetime import datetime

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.append(ROOT)
sys.path.append(os.path.join(ROOT, "edge"))

REPORT = os.path.join(ROOT, "reports", "timing_results.txt")


def save(text):
    print(text)
    os.makedirs(os.path.dirname(REPORT), exist_ok=True)
    with open(REPORT, "a", encoding="utf-8") as f:
        f.write(f"[{datetime.now():%Y-%m-%d %H:%M:%S}]\n{text}\n\n")


def stats(values_ms):
    a = np.array(values_ms)
    return (f"mean {a.mean():.1f} ms | median {np.median(a):.1f} ms | "
            f"95th percentile {np.percentile(a, 95):.1f} ms | max {a.max():.1f} ms")


# ---------------------------------------------------------------- NFR9
def measure_inference(n=200):
    from ai_models.inference import HealthMonitor
    from simulate_sensors import (VibrationReplay, gen_temperature, gen_current,
                                  gen_tension)
    print("Loading the models (this takes a little while)...")
    monitor = HealthMonitor.load()
    replay = VibrationReplay()
    for i in range(60):                       # fill the 50 s buffers
        monitor.add_reading("temperature", gen_temperature(None, i))
        monitor.add_reading("current", gen_current(None))
        monitor.add_reading("tension", gen_tension(i, None))
    window = replay.window(False)
    for _ in range(5):                        # warm-up calls, not measured
        monitor.predict(window)

    total, vib_only, therm_only, tens_only, fusion_only = [], [], [], [], []
    for k in range(n):
        window = replay.window(k % 2 == 1)    # half healthy, half faulty windows
        t0 = time.perf_counter()
        monitor.predict(window)
        total.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        monitor._vibration_score(window)
        vib_only.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        monitor._thermal_score()
        therm_only.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        monitor._tension_score()
        tens_only.append((time.perf_counter() - t0) * 1000)
        t0 = time.perf_counter()
        monitor.meta_model.predict_proba(np.array([[0.1, 0.2, 0.3]]))
        fusion_only.append((time.perf_counter() - t0) * 1000)

    # the compiled call must give the same scores as the plain predict()
    series = np.stack([monitor.buffers["temperature"], monitor.buffers["current"]], axis=1)
    xt = monitor.thermal_scaler.transform(series.reshape(1, -1)).reshape(1, 50, 2)
    diff = abs(float(monitor.thermal_model.predict(xt, verbose=0)[0][0])
               - monitor._thermal_score())
    verdict = "PASS" if np.percentile(total, 95) < 200 else "FAIL"
    save("NFR9 - AI inference time per vibration window "
         f"({n} windows, this computer, CPU only)\n"
         f"  Full prediction (3 models + fusion): {stats(total)}\n"
         f"  Vibration model alone:               {stats(vib_only)}\n"
         f"  Thermal model alone:                 {stats(therm_only)}\n"
         f"  Tension model alone:                 {stats(tens_only)}\n"
         f"  Fusion model alone:                  {stats(fusion_only)}\n"
         f"  Score difference compiled vs plain predict (thermal): {diff:.2e}\n"
         f"  Target: under 200 ms (95th percentile) -> {verdict}")


def measure_profiles(n=200):
    """NFR9 for the start-up model (Machine 2) and the hydraulic model (Machine 3)."""
    from ai_models.hydraulic_model import CHANNELS, HydraulicMonitor
    from ai_models.startup_model import StartupMonitor

    d = np.load(os.path.join(ROOT, "data", "processed", "startup_replay.npz"))
    startups = np.split(d["flat"], np.cumsum(d["lengths"])[:-1])
    m2 = StartupMonitor.load()
    for s in startups[:5]:
        m2.predict(s)                                         # warm-up, not measured
    t2 = []
    for k in range(n):
        s = startups[k % len(startups)]
        t0 = time.perf_counter()
        m2.predict(s)
        t2.append((time.perf_counter() - t0) * 1000)

    h = np.load(os.path.join(ROOT, "data", "processed", "hydraulic_replay.npz"))
    m3 = HydraulicMonitor.load()
    t3 = []
    for k in range(n + 5):
        i = (k * 37) % len(h["labels"])
        ch = np.concatenate([h["temps"][i], h["power"][i][:, None], h["vib"][i][:, None]], axis=1)
        for row in ch[:10]:
            for name, value in zip(CHANNELS, row):
                m3.add_reading(name, value)
        t0 = time.perf_counter()
        m3.predict()
        if k >= 5:
            t3.append((time.perf_counter() - t0) * 1000)
    save("NFR9 - AI inference time of the Machine 2 and Machine 3 models "
         f"({n} predictions each, this computer, CPU only)\n"
         f"  Machine 2, one start-up (features + model): {stats(t2)}\n"
         f"  Machine 3, one 10 s window (features + model): {stats(t3)}\n"
         "  Target: under 200 ms (95th percentile) -> "
         + ("PASS" if max(np.percentile(t2, 95), np.percentile(t3, 95)) < 200 else "FAIL"))


# ---------------------------------------------------------------- NFR11
def measure_dashboard(n=50):
    from database import db_manager
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        db_manager.get_recent_predictions(limit=100)
        for s in ("vibration", "temperature", "current", "tension"):
            db_manager.get_recent_readings(s, limit=100)
        db_manager.get_recent_alerts(limit=10)
        times.append((time.perf_counter() - t0) * 1000)
    verdict = "PASS" if np.percentile(times, 95) < 2000 else "FAIL"
    save("NFR11 - dashboard data loading "
         f"({n} repetitions of everything one refresh reads from the database)\n"
         f"  {stats(times)}\n"
         "  Target: under 2 s -> " + verdict + "\n"
         "  (The page load seen in the browser is measured separately by hand.)")


def measure_page(runs=5, url="http://localhost:8501"):
    """Opens the dashboard in a hidden Chromium browser (fresh session each run,
    no cache), logs in, and times how long the AI banner and scores take to appear.
    Needs the platform running for more than 50 s (warm-up finished)."""
    import getpass
    from playwright.sync_api import sync_playwright
    user = input("Dashboard username: ").strip()
    password = getpass.getpass("Dashboard password: ")
    first, after = [], []
    with sync_playwright() as p:
        browser = p.chromium.launch()
        for i in range(1, runs + 1):
            ctx = browser.new_context()              # new session, empty cache
            page = ctx.new_page()
            t0 = time.perf_counter()
            page.goto(url)
            page.get_by_label("Username").fill(user)  # login form is visible
            t_form = time.perf_counter() - t0
            page.get_by_label("Password", exact=True).fill(password)
            t1 = time.perf_counter()
            page.get_by_role("button", name="Log in").click()
            page.get_by_text("Vibration model").first.wait_for(timeout=60000)
            t_dash = time.perf_counter() - t1
            first.append(t_form * 1000)
            after.append(t_dash * 1000)
            print(f"  run {i}: login page {t_form:.2f} s, dashboard after login {t_dash:.2f} s")
            ctx.close()
        browser.close()
    verdict = "PASS" if max(after) < 2000 and max(first) < 2000 else "FAIL"
    save("NFR11 - real page load in a hidden Chromium browser "
         f"({runs} runs, fresh session and empty cache each time, same computer as the server)\n"
         f"  Login page ready:                  {stats(first)}\n"
         f"  Dashboard visible after login:     {stats(after)}\n"
         "  Target: under 2 s -> " + verdict)


# ---------------------------------------------------------------- NFR10
def last_alert_id(conn):
    row = conn.execute("SELECT MAX(id) FROM alerts").fetchone()
    return row[0] or 0


def last_statuses(conn, k=5):
    rows = conn.execute("SELECT status FROM predictions ORDER BY id DESC LIMIT ?",
                        (k,)).fetchall()
    return [r[0] for r in rows]


def publish_control(vib, thermal, tension):
    import paho.mqtt.publish as publish
    from simulate_sensors import CONTROL_TOPIC
    publish.single(CONTROL_TOPIC,
                   json.dumps({"vibration": vib, "thermal": thermal, "tension": tension}),
                   hostname="localhost", port=1883)


def measure_alert(reps=3):
    import sqlite3
    from database import db_manager
    results = []
    print("Make sure start_platform.bat is running and the dashboard banner is green.\n")
    for rep in range(1, reps + 1):
        conn = sqlite3.connect(db_manager.DB_PATH)
        # 1. wait until the machine is healthy
        print(f"Run {rep}/{reps}: waiting for HEALTHY status...")
        t_wait = time.time()
        while last_statuses(conn) != ["HEALTHY"] * 5:
            if time.time() - t_wait > 180:
                print("  The status did not become HEALTHY within 3 minutes. Stopping.")
                conn.close()
                return
            time.sleep(1)
        # 2. inject the three faults and time the first new alert
        before = last_alert_id(conn)
        t0 = time.time()
        publish_control(True, True, True)
        first_any = first_critical = None
        while time.time() - t0 < 60:
            rows = conn.execute("SELECT severity FROM alerts WHERE id > ? ORDER BY id",
                                (before,)).fetchall()
            if rows and first_any is None:
                first_any = time.time() - t0
            if any(r[0] == "critical" for r in rows):
                first_critical = time.time() - t0
                break
            time.sleep(0.05)
        conn.close()
        # 3. reset
        publish_control(False, False, False)
        print(f"  first alert after {first_any if first_any is None else round(first_any, 2)} s, "
              f"first critical alert after "
              f"{first_critical if first_critical is None else round(first_critical, 2)} s")
        results.append((first_any, first_critical))
        time.sleep(5)

    crit = [c for _, c in results if c is not None]
    anyv = [a for a, _ in results if a is not None]
    lines = ["NFR10 - delay from fault injection to the alert in the database "
             f"({reps} runs, all three faults injected together)"]
    for i, (a, c) in enumerate(results, 1):
        lines.append(f"  run {i}: first alert {a if a is None else round(a, 2)} s, "
                     f"critical alert {c if c is None else round(c, 2)} s")
    if crit:
        worst = max(crit)
        lines.append(f"  worst critical alert: {worst:.2f} s; adding at most 3 s for the "
                     f"dashboard refresh gives {worst + 3:.2f} s")
        lines.append("  Target: critical alert within 10 s -> "
                     + ("PASS" if worst + 3 < 10 else "FAIL"))
    else:
        lines.append("  No critical alert was seen. Target not met.")
    save("\n".join(lines))


if __name__ == "__main__":
    part = sys.argv[1] if len(sys.argv) > 1 else ""
    if part == "inference":
        measure_inference()
    elif part == "profiles":
        measure_profiles()
    elif part == "dashboard":
        measure_dashboard()
    elif part == "page":
        measure_page()
    elif part == "alert":
        measure_alert()
    else:
        print("Usage: python ai_models\\measure_timing.py inference | profiles | dashboard | page | alert")
