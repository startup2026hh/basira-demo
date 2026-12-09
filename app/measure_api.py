r"""
app/measure_api.py

Measures the response time of the platform as a user sees it (requirements NFR10 and NFR11).
The platform (API, listener, simulator) must be running. Run it from the project folder:

    python app\measure_api.py                      # response time of the API routes used by the pages
    python app\measure_api.py --alert-delay machine3 thermal
    python app\measure_api.py --alert-delay machine2 ring

The first form calls each route 50 times and prints mean / 95th percentile / maximum in ms.
The second form switches a fault on and measures the seconds until the new alert is visible
through the API (needs an admin or manager login). Before each run it waits until the machine
is HEALTHY again (an alert is only raised when the status changes). The fault is switched off at the end.
Results are also saved in  reports\api_timing.csv .
"""

import argparse
import csv
import getpass
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import api_client  # noqa: E402

REPEATS = 50
WARM_UP = 3
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "reports", "api_timing.csv")


def percentile(values, q):
    values = sorted(values)
    if not values:
        return 0.0
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def timed(fn):
    t0 = time.perf_counter()
    fn()
    return (time.perf_counter() - t0) * 1000.0


def login(client_cls=api_client.Client):
    user = input("User name: ").strip()
    password = getpass.getpass("Password: ")
    anonymous = client_cls()
    t0 = time.perf_counter()
    data = anonymous.post("/login", {"username": user, "password": password})
    login_ms = (time.perf_counter() - t0) * 1000.0
    return client_cls(token=data["token"]), login_ms, data.get("role", "")


def measure_routes(client, login_ms):
    machines = client.get("/machines")
    routes = [("GET /overview", lambda: client.get("/overview")),
              ("GET /machines", lambda: client.get("/machines")),
              ("GET /alerts (200)", lambda: client.get("/alerts", limit=200)),
              ("GET /tasks", lambda: client.get("/tasks"))]
    for m in machines:
        routes.append((f"GET /machines/{m['id']}/live", lambda mid=m["id"]: client.get(
            f"/machines/{mid}/live", limit=100)))
    rows = [("POST /login (incl. hashing)", 1, login_ms, login_ms, login_ms)]
    for name, fn in routes:
        for _ in range(WARM_UP):
            fn()
        times = [timed(fn) for _ in range(REPEATS)]
        rows.append((name, REPEATS, sum(times) / len(times), percentile(times, 0.95), max(times)))
    return rows


def measure_alert_delay(client, machine, fault, timeout=120):
    """Seconds between switching a fault on and the first NEW alert visible through the API."""
    client.post(f"/machines/{machine}/faults", {fault: False})
    # An alert is raised when the status CHANGES, so every run must start from HEALTHY.
    # Wait until the machine is HEALTHY again (the previous run may have left it in FAULT).
    t_wait = time.perf_counter()
    while client.get(f"/machines/{machine}").get("status") != "HEALTHY":
        if time.perf_counter() - t_wait > 90:
            return None
        time.sleep(1)
    time.sleep(2)
    known = {a["id"] for a in client.get("/alerts", machine_id=machine, limit=50)}
    t0 = time.perf_counter()
    client.post(f"/machines/{machine}/faults", {fault: True})
    delay = None
    try:
        while time.perf_counter() - t0 < timeout:
            fresh = [a for a in client.get("/alerts", machine_id=machine, limit=50) if a["id"] not in known]
            if fresh:
                delay = time.perf_counter() - t0
                break
            time.sleep(0.2)
    finally:
        client.post(f"/machines/{machine}/faults", {fault: False})
    return delay


def save(rows, path=OUT):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["route", "calls", "mean_ms", "p95_ms", "max_ms"])
        for r in rows:
            w.writerow([r[0], r[1], f"{r[2]:.1f}", f"{r[3]:.1f}", f"{r[4]:.1f}"])


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--alert-delay", nargs=2, metavar=("MACHINE", "FAULT"),
                   help="machine id and fault name (thermal, vibration, tension, bar1, bar2, ring)")
    args = p.parse_args(argv)
    client, login_ms, role = login()
    print(f"Logged in (role: {role}).")
    if args.alert_delay:
        machine, fault = args.alert_delay
        runs = []
        for i in range(3):
            d = measure_alert_delay(client, machine, fault)
            print(f"run {i + 1}: " + ("no alert (the machine did not return to HEALTHY, or no alert within 120 s)" if d is None else f"{d:.2f} s"))
            runs.append(d)
            time.sleep(5)
        return runs
    rows = measure_routes(client, login_ms)
    print(f"{'route':45s} {'calls':>5s} {'mean ms':>9s} {'p95 ms':>9s} {'max ms':>9s}")
    for name, n, mean, p95, mx in rows:
        print(f"{name:45s} {n:5d} {mean:9.1f} {p95:9.1f} {mx:9.1f}")
    save(rows)
    print("Saved", os.path.abspath(OUT))
    return rows


if __name__ == "__main__":
    main()
