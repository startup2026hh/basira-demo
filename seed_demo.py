"""Creates the database, the three demo machines and the demo accounts (first start of the container)."""
import os
import secrets
import sys

sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from app import auth                     # noqa: E402
from database import db_manager          # noqa: E402

db_manager.init_db()
if db_manager.get_machine("machine4") is not None:      # the live prototype is not part of the hosted demo
    db_manager.delete_machine("machine4")
admin_pw = os.environ.get("AIOT_ADMIN_PASSWORD") or secrets.token_urlsafe(9)
demo_pw = os.environ.get("AIOT_DEMO_PASSWORD") or "Basira2026"
auth.save_user("admin", admin_pw, "admin")
auth.save_user("demo", demo_pw, "manager")
print("Accounts ready: admin (administrator), demo (manager)")
if not os.environ.get("AIOT_ADMIN_PASSWORD"):
    print("Generated admin password:", admin_pw)
