"""
app/api_client.py - the Streamlit pages talk to the platform ONLY through this module
(HTTP calls to the FastAPI backend). No page touches the database directly.
"""

import os

import requests

# 127.0.0.1 and not "localhost": on Windows "localhost" first tries IPv6 and wastes ~1 s per request
API_URL = os.environ.get("AIOT_API", "http://127.0.0.1:8000")
_SESSION = requests.Session()          # keeps the connection open between requests
TIMEOUT = 10


class ApiError(Exception):
    def __init__(self, status, detail):
        super().__init__(detail)
        self.status = status
        self.detail = detail


def error_text(response):
    """The message of a failed response (FastAPI sends {"detail": ...})."""
    try:
        detail = response.json().get("detail", response.text)
    except Exception:
        return response.text or f"HTTP {response.status_code}"
    if isinstance(detail, list):          # validation errors
        return "; ".join(str(d.get("msg", d)) for d in detail)
    return str(detail)


class Client:
    def __init__(self, token=None, base_url=None):
        self.token = token
        self.base_url = (base_url or API_URL).rstrip("/")

    def request(self, method, path, **kwargs):
        headers = {"Authorization": f"Bearer {self.token}"} if self.token else {}
        try:
            r = _SESSION.request(method, self.base_url + path, headers=headers,
                                 timeout=TIMEOUT, **kwargs)
        except requests.exceptions.RequestException:
            raise ApiError(0, "Cannot reach the platform API. Is it running? "
                              "(python -m uvicorn api.main:app --port 8000)")
        if r.status_code >= 400:
            raise ApiError(r.status_code, error_text(r))
        if "application/json" in r.headers.get("content-type", ""):
            return r.json()
        return r.text

    def get(self, path, **params):
        return self.request("GET", path, params={k: v for k, v in params.items() if v not in (None, "")})

    def post(self, path, body=None):
        return self.request("POST", path, json=body or {})

    def put(self, path, body):
        return self.request("PUT", path, json=body)

    def delete(self, path):
        return self.request("DELETE", path)

    def login(self, username, password):
        data = self.request("POST", "/login", json={"username": username, "password": password})
        self.token = data["token"]
        return data
