r"""
app/make_report.py

Creates a maintenance report (HTML file) from everything stored in the
database: machine status, fault episodes, sensor statistics and alerts.

Run with:
    python app\make_report.py
The report is saved in the 'reports' folder. Double-click it to open it
in your browser (you can print it as PDF from there: Ctrl+P).
"""

import html
import os
import sys
from datetime import datetime

sys.path.append(os.path.join(os.path.dirname(__file__), ".."))
from database import db_manager  # noqa: E402

REPORTS_DIR = os.path.join(os.path.dirname(__file__), "..", "reports")
SENSORS = [("vibration", "g RMS"), ("temperature", "°C"), ("current", "A"), ("tension", "V"), ("humidity", "%"),
           ("temperature2", "°C"), ("temperature3", "°C"), ("temperature4", "°C"), ("power", "W"),
           ("vibration_mms", "mm/s"), ("startup_peak", "A"), ("startup_duration", "s"),
           ("startup_current", "A"), ("vibration_rms", "g"), ("vibration_low", "g"), ("vibration_mid", "g"),
           ("vibration_high", "g"), ("vibration_peak", "g")]


def parse(ts):
    return datetime.fromisoformat(ts)


def fault_episodes(preds):
    """Groups consecutive FAULT predictions. Returns [(start, end, mean vib, mean thermal, mean tension, mean fused)]."""
    episodes, current = [], []
    for p in preds:
        if p[5] == "FAULT":
            current.append(p)
        elif current:
            episodes.append(current)
            current = []
    if current:
        episodes.append(current)
    out = []
    for ep in episodes:
        n = len(ep)
        out.append((ep[0][0], ep[-1][0],
                    sum(p[1] for p in ep) / n, sum(p[2] for p in ep) / n, sum(p[3] for p in ep) / n,
                    sum(p[4] for p in ep) / n))
    return out


def recommendation(status):
    if status == "FAULT":
        return ("danger", "Immediate action: stop the machine if possible and inspect it "
                          "(bearings, supply voltage, cooling).")
    if status == "WARNING":
        return ("warn", "Schedule an inspection soon: the AI sees early signs of a problem.")
    return ("ok", "No action needed: the machine is healthy.")


def sensor_table(machine_id="machine1"):
    rows = ""
    for name, unit in SENSORS:
        data = db_manager.get_recent_readings(name, limit=100000, machine_id=machine_id)
        values = [r[1] for r in data]
        anomalies = sum(r[2] for r in data)
        if not values and name != "vibration" and name not in ("temperature", "current", "tension", "humidity"):
            continue                       # sensors this machine does not have are not listed
        if values:
            rows += (f"<tr><td>{name.capitalize()} ({unit})</td><td>{len(values)}</td>"
                     f"<td>{min(values):.2f}</td><td>{sum(values) / len(values):.2f}</td>"
                     f"<td>{max(values):.2f}</td><td>{anomalies}</td></tr>")
        else:
            rows += f"<tr><td>{name.capitalize()} ({unit})</td><td colspan='5'>no data</td></tr>"
    return rows


def build_html(machine_id="machine1"):
    preds = db_manager.get_recent_predictions(limit=1000000, machine_id=machine_id)
    alerts = db_manager.get_recent_alerts(limit=50, machine_id=machine_id)
    now = datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S")
    info = db_manager.get_machine(machine_id)
    machine_label = info["name"] if info else machine_id

    if preds:
        last = preds[-1]
        statuses = [p[5] for p in preds]
        total = len(statuses)
        pct = {s: 100 * statuses.count(s) / total for s in ("HEALTHY", "WARNING", "FAULT")}
        period = f"{preds[0][0][:19].replace('T', ' ')} to {preds[-1][0][:19].replace('T', ' ')} (UTC)"
        cls, advice = recommendation(last[5])
        status_block = (f"<div class='box {cls}'><b>Current status: {last[5]}</b> "
                        f"(fused fault probability {last[4]:.2f})<br>{html.escape(advice)}</div>")
        summary = (f"<p>Period: {period}<br>AI predictions: {total}<br>"
                   f"Time HEALTHY: {pct['HEALTHY']:.1f} % &nbsp; WARNING: {pct['WARNING']:.1f} % "
                   f"&nbsp; FAULT: {pct['FAULT']:.1f} %</p>")
        eps = fault_episodes(preds)
        if eps:
            ep_rows = ""
            fusion = (info or {}).get("profile", "fusion") == "fusion"
            for i, (s, e, v, t, te, fu) in enumerate(eps, 1):
                dur = int((parse(e) - parse(s)).total_seconds()) + 1
                if fusion:
                    ep_rows += (f"<tr><td>{i}</td><td>{s[:19].replace('T', ' ')}</td><td>{dur} s</td>"
                                f"<td>{v:.2f}</td><td>{t:.2f}</td><td>{te:.2f}</td></tr>")
                else:
                    ep_rows += (f"<tr><td>{i}</td><td>{s[:19].replace('T', ' ')}</td><td>{dur} s</td>"
                                f"<td>{fu:.2f}</td></tr>")
            if fusion:
                episodes = ("<table><tr><th>#</th><th>Start (UTC)</th><th>Duration</th>"
                            "<th>Vibration score</th><th>Thermal score</th><th>Tension score</th></tr>"
                            + ep_rows + "</table>")
            else:
                episodes = ("<table><tr><th>#</th><th>Start (UTC)</th><th>Duration</th>"
                            "<th>Mean fault score</th></tr>" + ep_rows + "</table>")
        else:
            episodes = "<p>No fault episode recorded.</p>"
    else:
        status_block = "<div class='box warn'>No AI prediction recorded yet.</div>"
        summary = episodes = ""

    if alerts:
        al_rows = "".join(
            f"<tr><td>{a[0][:19].replace('T', ' ')}</td><td>{html.escape(a[3])}</td>"
            f"<td>{html.escape(a[2])}</td></tr>" for a in alerts)
        alerts_html = "<table><tr><th>Time (UTC)</th><th>Severity</th><th>Message</th></tr>" + al_rows + "</table>"
    else:
        alerts_html = "<p>No alerts recorded.</p>"

    return f"""<!doctype html><html><head><meta charset="utf-8"><title>AIoT-10 Maintenance report</title>
<style>
body{{font-family:Arial,sans-serif;max-width:900px;margin:30px auto;padding:0 16px;color:#222}}
h1{{margin-bottom:0}} h2{{border-bottom:2px solid #ddd;padding-bottom:4px;margin-top:28px}}
table{{border-collapse:collapse;width:100%;font-size:14px}}
th,td{{border:1px solid #ccc;padding:6px 8px;text-align:left}} th{{background:#f0f0f0}}
.box{{padding:12px;border-radius:6px;margin:12px 0}}
.ok{{background:#e3f6e8}} .warn{{background:#fff1d6}} .danger{{background:#fbe0e0}}
.small{{color:#666;font-size:13px}}
</style></head><body>
<h1>AIoT-10: Maintenance report</h1>
<p class="small">{html.escape(machine_label)} &mdash; AI-IoT predictive maintenance platform &mdash; generated {now} UTC</p>
{status_block}
<h2>1. Summary</h2>{summary}
<h2>2. Fault episodes</h2>{episodes}
<h2>3. Sensor statistics</h2>
<table><tr><th>Sensor</th><th>Readings</th><th>Min</th><th>Mean</th><th>Max</th><th>Out of range</th></tr>
{sensor_table(machine_id)}</table>
<h2>4. Alerts (latest 50)</h2>{alerts_html}
<p class="small">Fault scores come from the vibration, thermal and tension models, combined by a fusion
meta-model. Thresholds: WARNING &ge; 0.30, FAULT &ge; 0.5.</p>
</body></html>"""


def main():
    db_manager.init_db()
    os.makedirs(REPORTS_DIR, exist_ok=True)
    name = datetime.now().strftime("maintenance_report_%Y%m%d_%H%M%S.html")
    path = os.path.abspath(os.path.join(REPORTS_DIR, name))
    with open(path, "w", encoding="utf-8") as f:
        f.write(build_html())
    print("Report saved:", path)


if __name__ == "__main__":
    main()
