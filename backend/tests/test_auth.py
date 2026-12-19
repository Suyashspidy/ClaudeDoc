"""Login, tokens and job ownership."""
import base64
import json
import sys
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

from app import auth, users  # noqa: E402
from app.main import app  # noqa: E402
from config.settings import settings  # noqa: E402

PASSWORD = "correct-horse-1"


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "user_db_path", tmp_path / "users" / "users.db")
    monkeypatch.setattr(settings, "report_dir", tmp_path / "rep")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "up")
    monkeypatch.setattr(auth, "_failures", {})
    (tmp_path / "up").mkdir()
    for name in ("alice", "bob"):
        auth.add_user(name, PASSWORD)


client = TestClient(app)


def _login(username="alice", password=PASSWORD):
    return client.post("/api/v1/auth/login", json={"username": username, "password": password})


def _headers(username="alice"):
    return {"Authorization": f"Bearer {_login(username).json()['access_token']}"}


def _job_for(owner):
    job_id = str(uuid.uuid4())
    auth.record_job(job_id, owner)
    (settings.report_dir / job_id).mkdir(parents=True)
    (settings.report_dir / job_id / "report.json").write_text(json.dumps({"total_pages": 1, "pages": []}))
    return job_id


def test_login_and_me():
    r = _login()
    assert r.status_code == 200 and r.json()["username"] == "alice"
    assert client.get("/api/v1/auth/me", headers=_headers()).json() == {"username": "alice"}


@pytest.mark.parametrize("username,password", [("alice", "wrong-password"), ("nobody", PASSWORD)])
def test_wrong_login_is_refused_the_same_way(username, password):
    r = _login(username, password)
    assert r.status_code == 401 and r.json()["detail"] == "Wrong username or password."


@pytest.mark.parametrize("method,path", [
    ("GET", "/api/v1/status/{job}"), ("GET", "/api/v1/report/{job}"), ("GET", "/api/v1/report/{job}/pdf"),
    ("GET", "/api/v1/report/{job}/page/1"), ("GET", "/api/v1/document/{job}/page/1"),
    ("POST", "/api/v1/document/{job}/delete-blank-pages"), ("DELETE", "/api/v1/job/{job}"),
    ("POST", "/api/v1/upload"), ("GET", "/api/v1/auth/me"),
])
def test_every_route_needs_a_login(method, path):
    job = _job_for("alice")
    assert client.request(method, path.format(job=job)).status_code == 401
    bad = {"Authorization": "Bearer not.a-token"}
    assert client.request(method, path.format(job=job), headers=bad).status_code == 401


def test_health_and_docs_stay_open():
    assert client.get("/health").status_code == 200


def test_report_files_are_not_served_as_static_files():
    job = _job_for("alice")
    assert client.get(f"/static/{job}/report.json").status_code == 404


def test_users_only_see_their_own_jobs():
    job = _job_for("alice")
    assert client.get(f"/api/v1/report/{job}", headers=_headers("alice")).status_code == 200
    # Someone else's job looks exactly like a job that does not exist.
    theirs = client.get(f"/api/v1/report/{job}", headers=_headers("bob"))
    missing = client.get(f"/api/v1/report/{uuid.uuid4()}", headers=_headers("bob"))
    assert theirs.status_code == missing.status_code == 404
    assert theirs.json() == missing.json()
    assert client.delete(f"/api/v1/job/{job}", headers=_headers("bob")).status_code == 404
    assert (settings.report_dir / job).exists()


def test_owner_can_delete_their_job():
    job = _job_for("alice")
    assert client.delete(f"/api/v1/job/{job}", headers=_headers()).status_code == 200
    assert auth.job_owner(job) is None


def test_upload_records_the_owner(monkeypatch):
    monkeypatch.setattr("app.api.routes.process_document.apply_async", lambda **kw: None)
    r = client.post("/api/v1/upload", headers=_headers(), files={"file": ("a.png", b"x", "image/png")})
    assert r.status_code == 200
    assert auth.job_owner(r.json()["job_id"]) == "alice"


def test_tampered_token_is_refused():
    token = _login().json()["access_token"]
    payload, sig = token.split(".")
    data = json.loads(base64.urlsafe_b64decode(payload + "=="))
    data["u"] = "bob"
    forged = base64.urlsafe_b64encode(json.dumps(data).encode()).rstrip(b"=").decode()
    assert auth.user_from_token(f"{forged}.{sig}") is None


def test_expired_token_is_refused(monkeypatch):
    monkeypatch.setattr(settings, "token_lifetime_hours", -1)
    assert auth.user_from_token(_login().json()["access_token"]) is None


def test_password_change_and_removal_end_old_logins():
    token = _login().json()["access_token"]
    assert auth.user_from_token(token) == "alice"
    auth.set_password("alice", "another-password")
    assert auth.user_from_token(token) is None
    token = _login(password="another-password").json()["access_token"]
    auth.remove_user("alice")
    assert auth.user_from_token(token) is None


def test_lockout_after_repeated_failures():
    for _ in range(settings.login_max_failures):
        assert _login(password="wrong-password").status_code == 401
    assert _login().status_code == 429  # even the right password, for now
    assert _login("bob").status_code == 200  # other users are not affected


def test_secret_key_is_kept_between_restarts():
    first = auth._secret()
    assert auth._secret() == first and len(first) == 64


def test_cli(monkeypatch, capsys):
    monkeypatch.setattr(users.getpass, "getpass", lambda prompt="": "carol-password")
    users.main(["add", "carol"])
    assert _login("carol", "carol-password").status_code == 200
    users.main(["list"])
    assert capsys.readouterr().out.splitlines()[-3:] == ["alice", "bob", "carol"]
    with pytest.raises(SystemExit):
        users.main(["add", "carol"])  # already exists
    monkeypatch.setattr(users.getpass, "getpass", lambda prompt="": "short")
    with pytest.raises(SystemExit):
        users.main(["add", "dave"])  # password too short
