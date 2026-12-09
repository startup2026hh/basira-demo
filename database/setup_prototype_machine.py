"""
database/setup_prototype_machine.py

One-time update of an EXISTING database: adds Machine 4 (our live lab prototype, profile "prototype").
Machines 1 to 3 and all their data are NOT touched.
Run once (the platform can stay running):
    python database\\setup_prototype_machine.py

If Machine 4 already exists with another profile (for example because the listener registered it
automatically from the first ESP32 data, with the default "fusion" profile), its profile is corrected and the
readings stored under the wrong profile are deleted.
"""

import os
import sys

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
from database import db_manager  # noqa: E402


def main():
    db_manager.init_db()
    mid, name, loc, desc, profile = next(m for m in db_manager.DEFAULT_MACHINES if m[0] == "machine4")
    existing = db_manager.get_machine(mid)
    if existing is None:
        db_manager.add_machine(mid, name, loc, desc, profile)
        print(f"{mid} added: {name}  [{profile}]")
    elif existing["profile"] != profile:
        db_manager.update_machine(mid, name, loc, desc, profile)
        db_manager.clear_machine_data(mid)
        print(f"{mid} corrected to profile [{profile}] (its old data was deleted).")
    else:
        print(f"{mid} is already set up [{profile}]. Nothing to do.")
    print("Machines 1 to 3 were not changed. Done.")


if __name__ == "__main__":
    main()
