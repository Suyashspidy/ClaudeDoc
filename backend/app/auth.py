"""Login, user accounts and job ownership.

Accounts are created by an admin from the command line (see app/users.py); there is
no public sign-up. Each job belongs to the user who uploaded it, and only that user
can see it. Uses only the standard library: scrypt password hashes, HMAC-signed tokens
and a SQLite file.
"""
from __future__ import annotations
import base64
import hashlib
import hmac
import json
import secrets
import sqlite3
import threading
import time
from contextlib import closing
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.models.schemas import LoginRequest, LoginResponse
from config.settings import settings

# ── Password hashing ─────────────────────────────────────────────────────────
_SCRYPT = {"n": 2**14, "r": 8, "p": 1}


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, dklen=32, **_SCRYPT)
    return f"scrypt${salt.hex()}${digest.hex()}"


def verify_password(password: str, stored: str) -> bool:
    _, salt, digest = stored.split("$")
    test = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), dklen=32, **_SCRYPT)
    return hmac.compare_digest(test.hex(), digest)


# Checked against when the username is unknown, so a wrong name takes as long as a wrong password.
_DUMMY_HASH = hash_password(secrets.token_hex(8))


# ── Storage ──────────────────────────────────────────────────────────────────
def _db() -> sqlite3.Connection:
    path = Path(settings.user_db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, timeout=10)
    conn.execute("CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL,"
                 " created_at REAL NOT NULL)")
    conn.execute("CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, owner TEXT NOT NULL,"
                 " created_at REAL NOT NULL)")
    return conn


def add_user(username: str, password: str) -> None:
    if not username or len(password) < settings.min_password_length:
        raise ValueError(f"Username is required and the password needs {settings.min_password_length}+ characters.")
    with closing(_db()) as conn, conn:
        try:
            conn.execute("INSERT INTO users VALUES (?, ?, ?)", (username, hash_password(password), time.time()))
        except sqlite3.IntegrityError:
            raise ValueError(f"User {username!r} already exists.") from None


def set_password(username: str, password: str) -> None:
    """Changing a password also logs that user out everywhere."""
    if len(password) < settings.min_password_length:
        raise ValueError(f"The password needs {settings.min_password_length}+ characters.")
    with closing(_db()) as conn, conn:
        if not conn.execute("UPDATE users SET password_hash=? WHERE username=?",
                            (hash_password(password), username)).rowcount:
            raise ValueError(f"No user {username!r}.")


def remove_user(username: str) -> None:
    """Their jobs stay on disk but nobody can open them."""
    with closing(_db()) as conn, conn:
        if not conn.execute("DELETE FROM users WHERE username=?", (username,)).rowcount:
            raise ValueError(f"No user {username!r}.")


def list_users() -> list[str]:
    with closing(_db()) as conn:
        return [r[0] for r in conn.execute("SELECT username FROM users ORDER BY username")]


def _password_hash(username: str) -> str | None:
    with closing(_db()) as conn:
        row = conn.execute("SELECT password_hash FROM users WHERE username=?", (username,)).fetchone()
    return row[0] if row else None


def record_job(job_id: str, owner: str) -> None:
    with closing(_db()) as conn, conn:
        conn.execute("INSERT INTO jobs VALUES (?, ?, ?)", (job_id, owner, time.time()))


def forget_job(job_id: str) -> None:
    with closing(_db()) as conn, conn:
        conn.execute("DELETE FROM jobs WHERE job_id=?", (job_id,))


def job_owner(job_id: str) -> str | None:
    with closing(_db()) as conn:
        row = conn.execute("SELECT owner FROM jobs WHERE job_id=?", (job_id,)).fetchone()
    return row[0] if row else None


# ── Tokens ───────────────────────────────────────────────────────────────────
def _secret() -> bytes:
    """From settings, or made once and kept next to the user database so restarts keep logins."""
    if settings.auth_secret_key:
        return settings.auth_secret_key.encode()
    path = Path(settings.user_db_path).with_name("secret.key")
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        with open(path, "x") as f:  # "x": two processes starting together cannot both write it
            f.write(secrets.token_hex(32))
    except FileExistsError:
        pass
    return path.read_text().strip().encode()


def _b64(data: bytes) -> str:
    return base64.urlsafe_b64encode(data).rstrip(b"=").decode()


def _unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def _fingerprint(password_hash: str) -> str:
    """Part of each token, so a token stops working once the password changes."""
    return hashlib.sha256(password_hash.encode()).hexdigest()[:16]


def make_token(username: str, password_hash: str) -> str:
    payload = _b64(json.dumps({"u": username, "exp": int(time.time()) + settings.token_lifetime_hours * 3600,
                               "pw": _fingerprint(password_hash)}).encode())
    sig = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
    return f"{payload}.{sig}"


def user_from_token(token: str) -> str | None:
    try:
        payload, sig = token.split(".")
        expected = _b64(hmac.new(_secret(), payload.encode(), hashlib.sha256).digest())
        if not hmac.compare_digest(sig, expected):
            return None
        data = json.loads(_unb64(payload))
        if data["exp"] < time.time():
            return None
        stored = _password_hash(data["u"])  # None once the user is removed
        if stored is None or not hmac.compare_digest(data["pw"], _fingerprint(stored)):
            return None
        return data["u"]
    except (ValueError, KeyError, TypeError):
        return None


# ── Login throttling ─────────────────────────────────────────────────────────
# Kept in memory, per server process: after too many wrong passwords for one
# username, further attempts are refused for a while, even with the right password.
_failures: dict[str, list[float]] = {}
_failures_lock = threading.Lock()


def _locked_out(username: str) -> bool:
    cutoff = time.time() - settings.login_lockout_minutes * 60
    with _failures_lock:
        recent = [t for t in _failures.get(username, []) if t > cutoff]
        _failures[username] = recent
        return len(recent) >= settings.login_max_failures


def _note_failure(username: str) -> None:
    with _failures_lock:
        _failures.setdefault(username, []).append(time.time())


# ── FastAPI wiring ───────────────────────────────────────────────────────────
_bearer = HTTPBearer(auto_error=False)
_NOT_LOGGED_IN = HTTPException(status_code=401, detail="Not logged in, or the login has expired.",
                               headers={"WWW-Authenticate": "Bearer"})


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> str:
    user = user_from_token(credentials.credentials) if credentials else None
    if user is None:
        raise _NOT_LOGGED_IN
    return user


def require_job_owner(job_id: str, user: str) -> None:
    """Someone else's job gets the same 404 as a missing one, so job IDs cannot be probed."""
    if job_owner(str(job_id)) != user:
        raise HTTPException(status_code=404, detail="Job not found.")


router = APIRouter(prefix="/api/v1/auth", tags=["Auth"])


# Plain `def`: scrypt takes a moment, so FastAPI runs this in a thread.
@router.post("/login", response_model=LoginResponse, summary="Log in and get an access token")
def login(body: LoginRequest) -> LoginResponse:
    if _locked_out(body.username):
        raise HTTPException(status_code=429, detail="Too many failed logins. Try again later.")
    stored = _password_hash(body.username)
    ok = verify_password(body.password, stored or _DUMMY_HASH) and stored is not None
    if not ok:
        _note_failure(body.username)
        raise HTTPException(status_code=401, detail="Wrong username or password.")
    return LoginResponse(access_token=make_token(body.username, stored),
                         expires_in=settings.token_lifetime_hours * 3600, username=body.username)


@router.get("/me", summary="Who is logged in")
def me(user: str = Depends(current_user)) -> dict:
    return {"username": user}
