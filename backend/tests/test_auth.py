"""Login, tokens and job ownership."""
import base64
import json
import os
import subprocess
import sys
import threading
import uuid
from pathlib import Path

import cv2
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

from app import auth, users  # noqa: E402
from app.main import app  # noqa: E402
from config.settings import settings  # noqa: E402

PASSWORD = "correct-horse-1"
PNG = cv2.imencode(".png", np.full((8, 8, 3), 255, np.uint8))[1].tobytes()


@pytest.fixture(autouse=True)
def store(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "user_db_path", tmp_path / "users" / "users.db")
    monkeypatch.setattr(settings, "report_dir", tmp_path / "rep")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "up")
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
    # Checked on the app itself: the reports folder in this test is not the one a mount would serve.
    assert not [r for r in app.routes if getattr(r, "path", "").startswith("/static")]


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
    assert not (settings.report_dir / job).exists()


def test_half_deleted_job_can_be_deleted_again():
    job = _job_for("alice")
    (settings.report_dir / job / "report.json").unlink()
    (settings.report_dir / job).rmdir()  # files gone, ownership row left behind
    assert client.delete(f"/api/v1/job/{job}", headers=_headers()).status_code == 200
    assert auth.job_owner(job) is None


def test_new_account_with_an_old_name_does_not_get_old_jobs():
    job = _job_for("alice")
    auth.remove_user("alice")
    auth.add_user("alice", PASSWORD)
    assert client.get(f"/api/v1/report/{job}", headers=_headers()).status_code == 404


def test_upload_records_the_owner(monkeypatch):
    monkeypatch.setattr("app.api.routes.process_document.apply_async", lambda **kw: None)
    r = client.post("/api/v1/upload", headers=_headers(), files={"file": ("a.png", PNG, "image/png")})
    assert r.status_code == 200
    assert auth.job_owner(r.json()["job_id"]) == "alice"


@pytest.mark.parametrize("broken", ["record_job", "process_document.apply_async"])
def test_failed_upload_leaves_nothing_behind(monkeypatch, broken):
    def fail(*args, **kwargs):
        raise RuntimeError("broken")
    monkeypatch.setattr(f"app.api.routes.{broken}", fail)
    monkeypatch.setattr("app.api.routes.process_document.apply_async", fail)
    headers = _headers()
    with pytest.raises(RuntimeError):
        client.post("/api/v1/upload", headers=headers, files={"file": ("a.png", PNG, "image/png")})
    assert list(settings.upload_dir.iterdir()) == []
    with auth.closing(auth._db()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM jobs").fetchone()[0] == 0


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


def test_right_passwords_do_not_count_as_failures():
    for _ in range(settings.login_max_failures + 2):
        assert _login().status_code == 200


def test_attempts_sent_at_once_cannot_pass_the_limit():
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(_login(password="wrong-password").status_code))
               for _ in range(15)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert codes.count(401) == settings.login_max_failures and codes.count(429) == 15 - codes.count(401)


def test_old_failures_are_pruned_for_every_username(monkeypatch):
    for n in range(20):
        _login(f"made-up-{n}", "wrong-password")
    monkeypatch.setattr(settings, "login_lockout_minutes", 0)
    _login("someone-else", "wrong-password")
    with auth.closing(auth._db()) as conn:
        assert conn.execute("SELECT COUNT(*) FROM login_failures").fetchone()[0] <= 1


def test_password_changed_during_login_gives_no_stale_token(monkeypatch):
    real = auth.verify_password

    def verify_then_change(password, stored):
        ok = real(password, stored)
        if password == PASSWORD:
            auth.set_password("alice", "changed-meanwhile")
        return ok
    monkeypatch.setattr(auth, "verify_password", verify_then_change)
    assert _login().status_code == 401


@pytest.mark.parametrize("username,password", [("x" * 101, PASSWORD), ("carol", "y" * 1001), (" ", PASSWORD)])
def test_accounts_that_could_not_log_in_are_refused(username, password):
    with pytest.raises(ValueError):
        auth.add_user(username, password)


def test_secret_key_is_kept_between_restarts(monkeypatch):
    first = auth._secret()
    monkeypatch.setattr(auth, "_secrets", {})  # as after a restart
    assert auth._secret() == first and len(first) == 64


def test_processes_starting_together_agree_on_the_key(monkeypatch):
    keys = []

    def start():
        monkeypatch.setattr(auth, "_secrets", {})
        keys.append(auth._secret())
    threads = [threading.Thread(target=start) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert len(set(keys)) == 1 and len(keys[0]) == 64
    assert [p.name for p in settings.user_db_path.parent.iterdir() if p.suffix == ".tmp"] == []


@pytest.mark.skipif(os.name == "nt", reason="Windows has no Unix file modes")
def test_key_and_database_are_private():
    auth._secret()
    folder = settings.user_db_path.parent
    assert folder.stat().st_mode & 0o777 == 0o700
    for name in ("users.db", "secret.key"):
        assert (folder / name).stat().st_mode & 0o777 == 0o600


def test_account_command_works_from_backend_folder():
    env = {**os.environ, "USER_DB_PATH": str(settings.user_db_path), "PYTHONPATH": ""}
    out = subprocess.run([sys.executable, "-m", "app.users", "list"], cwd=ROOT / "backend",
                         env=env, capture_output=True, text=True, check=True).stdout
    assert out.split() == ["alice", "bob"]


def test_relative_database_path_counts_from_repository_root():
    from config.settings import Settings
    assert Settings(user_db_path="users/x.db").user_db_path == ROOT / "users" / "x.db"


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
