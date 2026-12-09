r"""
app/auth.py

Users, roles and login tokens for the platform.
Passwords are NEVER stored in clear text: we store a salted PBKDF2-SHA256
hash (200,000 iterations) in app/users.json, together with the user's role.

Roles:  admin (everything) | manager (alerts, tasks, demo faults) |
        technician (acknowledge alerts, update own tasks) | viewer (read only)

Create (or change) a user:
    python app\auth.py
"""

import hashlib
import hmac
import json
import os
import base64
import secrets
import time

USERS_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "users.json")
ITERATIONS = 200_000


def hash_password(password, salt=None):
    salt = salt or secrets.token_hex(16)
    digest = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(salt), ITERATIONS).hex()
    return f"{salt}${digest}"


def verify_password(password, stored):
    try:
        salt, _ = stored.split("$")
    except ValueError:
        return False
    return hmac.compare_digest(hash_password(password, salt), stored)


ROLES = ("admin", "manager", "technician", "viewer")
PERMISSIONS = {
    "ack_alert": ("admin", "manager", "technician"),
    "manage_tasks": ("admin", "manager"),          # create / assign / delete tasks
    "update_task": ("admin", "manager", "technician"),
    "manage_machines": ("admin",),
    "manage_users": ("admin",),
    "inject_faults": ("admin", "manager"),
}
TOKEN_HOURS = 12
SECRET_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "secret.key")


def has_permission(role, permission):
    return role in PERMISSIONS.get(permission, ())


def load_users():
    """{username: stored} where stored is a string (old format) or {"hash":..., "role":...}."""
    if not os.path.exists(USERS_FILE):
        return {}
    with open(USERS_FILE, encoding="utf-8") as f:
        return json.load(f)


def _write_users(users):
    with open(USERS_FILE, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def _hash_of(entry):
    return entry if isinstance(entry, str) else entry.get("hash", "")


def _role_of(entry):
    if isinstance(entry, str):
        return "admin"                   # users created before roles existed keep full rights
    return entry.get("role", "viewer") if entry.get("role") in ROLES else "viewer"


def save_user(username, password, role="viewer"):
    if role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    users = load_users()
    users[username] = {"hash": hash_password(password), "role": role}
    _write_users(users)


def get_role(username):
    entry = load_users().get(username)
    return None if entry is None else _role_of(entry)


def list_users():
    """[{"username":..., "role":...}] sorted by name (no password data)."""
    return [{"username": u, "role": _role_of(e)} for u, e in sorted(load_users().items())]


def set_role(username, role):
    """False if the user does not exist, the role is invalid, or it would remove the last admin."""
    users = load_users()
    if username not in users or role not in ROLES:
        return False
    if _role_of(users[username]) == "admin" and role != "admin" and _admin_count(users) <= 1:
        return False
    users[username] = {"hash": _hash_of(users[username]), "role": role}
    _write_users(users)
    return True


def delete_user(username):
    """False if the user does not exist or is the last admin."""
    users = load_users()
    if username not in users:
        return False
    if _role_of(users[username]) == "admin" and _admin_count(users) <= 1:
        return False
    del users[username]
    _write_users(users)
    return True


def _admin_count(users):
    return sum(1 for e in users.values() if _role_of(e) == "admin")


def check_login(username, password):
    users = load_users()
    entry = users.get(username)
    if entry is None:
        hash_password(password)          # same work either way, so timing doesn't reveal valid names
        return False
    return verify_password(password, _hash_of(entry))


# ---------------------------------------------------------------- login tokens
def _secret():
    env = os.environ.get("AIOT_SECRET")
    if env:
        return env.encode()
    if not os.path.exists(SECRET_FILE):
        with open(SECRET_FILE, "w", encoding="utf-8") as f:
            f.write(secrets.token_hex(32))
    with open(SECRET_FILE, encoding="utf-8") as f:
        return f.read().strip().encode()


def _b64(data):
    return base64.urlsafe_b64encode(data).decode().rstrip("=")


def _unb64(text):
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def make_token(username, hours=TOKEN_HOURS):
    body = _b64(json.dumps({"u": username, "exp": int(time.time() + hours * 3600)}).encode())
    sig = _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())
    return f"{body}.{sig}"


def verify_token(token):
    """Returns (username, role) for a valid, unexpired token of an existing user; else None.
    The role is read from users.json at every call, so role changes apply immediately."""
    try:
        body, sig = token.split(".")
        good = _b64(hmac.new(_secret(), body.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, good):
            return None
        data = json.loads(_unb64(body))
        if data["exp"] < time.time():
            return None
        role = get_role(data["u"])
        return None if role is None else (data["u"], role)
    except Exception:
        return None


def require_login():
    """Call at the top of the Streamlit page. Shows the login form and stops
    the page until the user is authenticated."""
    import streamlit as st

    if st.session_state.get("authenticated"):
        if st.sidebar.button("Log out"):
            st.session_state["authenticated"] = False
            st.rerun()
        st.sidebar.write(f"Logged in as **{st.session_state.get('user')}**")
        return

    st.title("🔒 AIoT-10 Login")
    if not load_users():
        st.error("No user exists yet. In Command Prompt run:  python app\\auth.py")
        st.stop()

    with st.form("login"):
        username = st.text_input("Username")
        password = st.text_input("Password", type="password")
        submitted = st.form_submit_button("Log in")

    if submitted:
        if check_login(username, password):
            st.session_state["authenticated"] = True
            st.session_state["user"] = username
            st.rerun()
        else:
            time.sleep(1)                # slows down password guessing
            st.error("Wrong username or password.")
    st.stop()


if __name__ == "__main__":
    import getpass
    name = input("Username: ").strip()
    role = input(f"Role {ROLES} [admin]: ").strip().lower() or "admin"
    if role not in ROLES:
        raise SystemExit(f"Role must be one of {ROLES}. Nothing saved.")
    pw1 = getpass.getpass("Password (typing is hidden): ")
    pw2 = getpass.getpass("Repeat password: ")
    if not name or not pw1:
        print("Username and password cannot be empty.")
    elif pw1 != pw2:
        print("The two passwords are different. Nothing saved.")
    else:
        save_user(name, pw1, role)
        print(f"User '{name}' ({role}) saved in {USERS_FILE}")
