"""Login, user accounts and job ownership.

Accounts are created by an admin from the command line (see app/users.py); there is
no public sign-up. Each job belongs to the user who uploaded it, and only that user
can see it. Uses only the standard library: scrypt password hashes, HMAC-signed tokens
and a SQLite file, which all API processes share.
"""
from __future__ import annotations
import base64
import hashlib
import hmac
import json
import os
import secrets
import sqlite3
import time
import uuid
from contextlib import closing
from pathlib import Path

from fastapi import APIRouter, Depends, HTTPException
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from app.models.schemas import MAX_PASSWORD_LENGTH, MAX_USERNAME_LENGTH, LoginRequest, LoginResponse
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


def _check_credentials(username: str, password: str) -> None:
    """The same limits as the login form, so every account made here can log in."""
    if not username.strip() or len(username) > MAX_USERNAME_LENGTH:
        raise ValueError(f"The username must be 1 to {MAX_USERNAME_LENGTH} characters.")
    if not settings.min_password_length <= len(password) <= MAX_PASSWORD_LENGTH:
        raise ValueError(f"The password must be {settings.min_password_length} to {MAX_PASSWORD_LENGTH} characters.")


# ── Storage ──────────────────────────────────────────────────────────────────
# The database and signing key let anyone who reads them make logins, so only the
# account running the API may read them (on Windows, chmod only sets read-only).
_private_files: set[Path] = set()


def _make_private_dir(folder: Path) -> None:
    folder.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(folder, 0o700)


def _make_private(path: Path) -> None:
    if path in _private_files:
        return
    _make_private_dir(path.parent)
    os.close(os.open(path, os.O_CREAT | os.O_RDWR, 0o600))
    os.chmod(path, 0o600)  # also fixes a file made before this check existed
    _private_files.add(path)


def _db() -> sqlite3.Connection:
    path = Path(settings.user_db_path)
    _make_private(path)
    conn = sqlite3.connect(path, timeout=10)
    conn.executescript("""
        CREATE TABLE IF NOT EXISTS users (username TEXT PRIMARY KEY, password_hash TEXT NOT NULL,
                                          created_at REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS jobs (job_id TEXT PRIMARY KEY, owner TEXT NOT NULL, created_at REAL NOT NULL);
        CREATE TABLE IF NOT EXISTS login_failures (id INTEGER PRIMARY KEY, username TEXT NOT NULL, at REAL NOT NULL);
        CREATE INDEX IF NOT EXISTS login_failures_user ON login_failures (username);
        CREATE INDEX IF NOT EXISTS login_failures_at ON login_failures (at);
    """)
    return conn


def add_user(username: str, password: str) -> None:
    _check_credentials(username, password)
    with closing(_db()) as conn, conn:
        try:
            conn.execute("INSERT INTO users VALUES (?, ?, ?)", (username, hash_password(password), time.time()))
        except sqlite3.IntegrityError:
            raise ValueError(f"User {username!r} already exists.") from None


def set_password(username: str, password: str) -> None:
    """Changing a password also logs that user out everywhere."""
    _check_credentials(username, password)
    with closing(_db()) as conn, conn:
        if not conn.execute("UPDATE users SET password_hash=? WHERE username=?",
                            (hash_password(password), username)).rowcount:
            raise ValueError(f"No user {username!r}.")


def remove_user(username: str) -> None:
    """Their jobs stay on disk, but nobody can open them, even a new account with the same name."""
    with closing(_db()) as conn, conn:
        if not conn.execute("DELETE FROM users WHERE username=?", (username,)).rowcount:
            raise ValueError(f"No user {username!r}.")
        conn.execute("DELETE FROM jobs WHERE owner=?", (username,))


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
_secrets: dict[Path, bytes] = {}


def _secret() -> bytes:
    """From settings, or made once and kept next to the user database so restarts keep logins."""
    if settings.auth_secret_key:
        return settings.auth_secret_key.encode()
    path = Path(settings.user_db_path).with_name("secret.key")
    if path not in _secrets:
        if not path.exists():
            # Written in full under a temporary name, then linked into place: a process
            # starting at the same moment sees either no key or the whole key, and the
            # first link wins.
            _make_private_dir(path.parent)
            tmp = path.with_name(f".secret-{secrets.token_hex(8)}.tmp")
            with os.fdopen(os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "w") as f:
                f.write(secrets.token_hex(32))
            try:
                os.link(tmp, path)
            except FileExistsError:
                pass
            finally:
                tmp.unlink()
        os.chmod(path, 0o600)
        key = path.read_text().strip()
        if len(key) < 32:
            raise RuntimeError(f"{path} holds no usable key. Delete it to make a new one (this ends all logins).")
        _secrets[path] = key.encode()
    return _secrets[path]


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
# Kept in the database, so every API process shares one count. Each login attempt
# reserves a failure before the password is checked, in one transaction, so attempts
# sent at the same moment cannot get past the limit. A correct password takes its
# reservation back. Old failures, for every username, are pruned on each attempt.
def _reserve_attempt(username: str) -> int | None:
    """The reserved failure's id, or None while the username is locked."""
    now = time.time()
    with closing(_db()) as conn:
        conn.isolation_level = None
        conn.execute("BEGIN IMMEDIATE")
        try:
            conn.execute("DELETE FROM login_failures WHERE at < ?", (now - settings.login_lockout_minutes * 60,))
            count = conn.execute("SELECT COUNT(*) FROM login_failures WHERE username=?", (username,)).fetchone()[0]
            attempt = None
            if count < settings.login_max_failures:
                attempt = conn.execute("INSERT INTO login_failures (username, at) VALUES (?, ?)",
                                       (username, now)).lastrowid
            conn.execute("COMMIT")
            return attempt
        except BaseException:
            conn.execute("ROLLBACK")
            raise


def _release_attempt(attempt: int) -> None:
    with closing(_db()) as conn, conn:
        conn.execute("DELETE FROM login_failures WHERE id=?", (attempt,))


# ── FastAPI wiring ───────────────────────────────────────────────────────────
_bearer = HTTPBearer(auto_error=False)
_NOT_LOGGED_IN = HTTPException(status_code=401, detail="Not logged in, or the login has expired.",
                               headers={"WWW-Authenticate": "Bearer"})
_WRONG_LOGIN = HTTPException(status_code=401, detail="Wrong username or password.")


def current_user(credentials: HTTPAuthorizationCredentials | None = Depends(_bearer)) -> str:
    user = user_from_token(credentials.credentials) if credentials else None
    if user is None:
        raise _NOT_LOGGED_IN
    return user


def require_job_owner(job_id: uuid.UUID | str, user: str) -> None:
    """Someone else's job gets the same 404 as a missing one, so job IDs cannot be probed."""
    if job_owner(str(job_id)) != user:
        raise HTTPException(status_code=404, detail="Job not found.")


router = APIRouter(prefix="/api/v1/auth", tags=["Auth"])


# Plain `def`: scrypt takes a moment, so FastAPI runs this in a thread.
@router.post("/login", response_model=LoginResponse, summary="Log in and get an access token")
def login(body: LoginRequest) -> LoginResponse:
    attempt = _reserve_attempt(body.username)
    if attempt is None:
        raise HTTPException(status_code=429, detail="Too many failed logins. Try again later.")
    stored = _password_hash(body.username)
    if not (verify_password(body.password, stored or _DUMMY_HASH) and stored is not None):
        raise _WRONG_LOGIN  # the reserved failure stays counted
    _release_attempt(attempt)
    # The password may have changed while it was being checked; a token for the old one would not work.
    if _password_hash(body.username) != stored:
        raise _WRONG_LOGIN
    return LoginResponse(access_token=make_token(body.username, stored),
                         expires_in=settings.token_lifetime_hours * 3600, username=body.username)


@router.get("/me", summary="Who is logged in")
def me(user: str = Depends(current_user)) -> dict:
    return {"username": user}
