r"""
app/backup.py

Backup of everything the platform needs to be restored:
  - the database (copied safely with SQLite's own backup function, even while the system runs)
  - the users file (login hashes)
  - the trained models (.keras, fusion_meta_model.pkl) and the scalers (.pkl)
The result is ONE zip file in the 'backups' folder. The 7 newest backups are kept.

Run with:
    python app\backup.py

To restore: unzip the backup and copy the files back to the same folders
(database\sensors.db, app\users.json, ai_models\saved_models\, data\processed\).
"""

import glob
import os
import shutil
import sqlite3
import zipfile
from datetime import datetime

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
KEEP = 7


def make_backup(root=ROOT, keep=KEEP):
    backups_dir = os.path.join(root, "backups")
    os.makedirs(backups_dir, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    zip_path = os.path.join(backups_dir, f"backup_{stamp}.zip")

    staging = os.path.join(backups_dir, f"_staging_{stamp}")
    os.makedirs(staging)
    saved = []
    try:
        # 1. database (consistent copy)
        db_src = os.path.join(root, "database", "sensors.db")
        if os.path.exists(db_src):
            dest = os.path.join(staging, "database", "sensors.db")
            os.makedirs(os.path.dirname(dest))
            src_conn, dst_conn = sqlite3.connect(db_src), sqlite3.connect(dest)
            with dst_conn:
                src_conn.backup(dst_conn)
            src_conn.close()
            dst_conn.close()
            saved.append("database/sensors.db")

        # 2. plain files
        patterns = [
            ("app", "users.json"),
            (os.path.join("ai_models", "saved_models"), "*.keras"),
            (os.path.join("ai_models", "saved_models"), "*.pkl"),
            (os.path.join("data", "processed"), "*.pkl"),
        ]
        for folder, pattern in patterns:
            for path in glob.glob(os.path.join(root, folder, pattern)):
                rel = os.path.relpath(path, root)
                dest = os.path.join(staging, rel)
                os.makedirs(os.path.dirname(dest), exist_ok=True)
                shutil.copy2(path, dest)
                saved.append(rel.replace(os.sep, "/"))

        # 3. zip
        with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
            for base, _, files in os.walk(staging):
                for f in files:
                    full = os.path.join(base, f)
                    z.write(full, os.path.relpath(full, staging))
    finally:
        shutil.rmtree(staging, ignore_errors=True)

    # 4. keep only the newest backups
    old = sorted(glob.glob(os.path.join(backups_dir, "backup_*.zip")))[:-keep]
    for path in old:
        os.remove(path)
    return zip_path, saved


if __name__ == "__main__":
    path, files = make_backup()
    print(f"Backup saved: {path}")
    print(f"{len(files)} files inside:")
    for f in files:
        print("  ", f)
