"""
database/setup_real_machines.py

One-time update of an EXISTING database: Machine 2 (induction-motor start-ups) and Machine 3 (hydraulic
power unit) now use real data replays. Their old simulated history is deleted, because it no longer belongs to this machine.
Run once, with the platform stopped:
    python database\\setup_real_machines.py
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from database import db_manager  # noqa: E402


def main():
    db_manager.init_db()
    for mid, name, loc, desc, profile in db_manager.DEFAULT_MACHINES:
        if db_manager.get_machine(mid) is None:
            db_manager.add_machine(mid, name, loc, desc, profile)
        else:
            db_manager.update_machine(mid, name, loc, desc, profile)
        print(f"{mid}: {name}  [{profile}]")
    for mid in ("machine2", "machine3"):
        db_manager.clear_machine_data(mid)
    print("Old simulated history of machine2 and machine3 deleted. Done.")


if __name__ == "__main__":
    main()
