"""Uploaded files are checked before processing, and crafted files cannot exhaust memory."""
import struct
import sys
import uuid
import zlib
from pathlib import Path

import cv2
import fitz
import numpy as np
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

from app import auth  # noqa: E402
from app.main import app  # noqa: E402
from app.services.pdf_processor import PDFProcessor, UnsafeUpload, validate_upload  # noqa: E402
from config.settings import settings  # noqa: E402

client = TestClient(app)


def _png(width=8, height=8) -> bytes:
    return cv2.imencode(".png", np.full((height, width, 3), 255, np.uint8))[1].tobytes()


def _png_header_only(width, height) -> bytes:
    """A tiny file whose header claims a huge image."""
    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", ihdr) + chunk(b"IDAT", zlib.compress(b"")) + chunk(b"IEND", b"")


def _pdf(pages=1, size=(595, 842), password=None) -> bytes:
    doc = fitz.open()
    for n in range(pages):
        doc.new_page(width=size[0], height=size[1]).insert_text((20, 40), f"page {n + 1}")
    if password:
        return doc.tobytes(encryption=fitz.PDF_ENCRYPT_AES_256, owner_pw=password, user_pw=password)
    return doc.tobytes()


@pytest.fixture(autouse=True)
def logged_in(tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "user_db_path", tmp_path / "users" / "users.db")
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "up")
    monkeypatch.setattr(settings, "report_dir", tmp_path / "rep")
    monkeypatch.setattr("app.api.routes.process_document.apply_async", lambda **kw: None)
    (tmp_path / "up").mkdir()
    auth.add_user("alice", "alice-password")
    token = client.post("/api/v1/auth/login", json={"username": "alice", "password": "alice-password"})
    client.headers["Authorization"] = f"Bearer {token.json()['access_token']}"


def _upload(name, data):
    return client.post("/api/v1/upload", files={"file": (name, data, "application/octet-stream")})


@pytest.mark.parametrize("name,data", [
    ("scan.pdf", _pdf()),
    ("photo.png", _png()),
    ("photo.jpg", cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))[1].tobytes()),
    ("photo.tiff", cv2.imencode(".tiff", np.zeros((8, 8, 3), np.uint8))[1].tobytes()),
    ("photo.bmp", cv2.imencode(".bmp", np.zeros((8, 8, 3), np.uint8))[1].tobytes()),
])
def test_real_files_are_accepted(name, data):
    assert _upload(name, data).status_code == 200


@pytest.mark.parametrize("name,data", [
    ("scan.pdf", b"just text, not a PDF"),
    ("scan.pdf", _png()),                       # an image renamed to .pdf
    ("photo.png", _pdf()),                      # a PDF renamed to .png
    ("photo.png", b"\x89PNG\r\n\x1a\n broken"),  # right start, broken file
    ("photo.jpg", _png()),                      # wrong image type for the name
    ("photo.webp", b"RIFF\x00\x00\x00\x00WAVEfmt "),
])
def test_files_that_are_not_what_they_claim_are_refused(name, data):
    r = _upload(name, data)
    assert r.status_code == 400
    assert list(settings.upload_dir.iterdir()) == []  # nothing is kept


def test_image_with_huge_claimed_size_is_refused():
    r = _upload("bomb.png", _png_header_only(50_000, 50_000))
    assert r.status_code == 400 and "limit" in r.json()["detail"]


def test_password_protected_pdf_is_refused():
    r = _upload("locked.pdf", _pdf(password="secret-pw"))
    assert r.status_code == 400 and "password" in r.json()["detail"]


def test_pdf_with_too_many_pages_is_refused(monkeypatch):
    monkeypatch.setattr(settings, "max_pages", 3)
    assert _upload("ok.pdf", _pdf(pages=3)).status_code == 200
    r = _upload("long.pdf", _pdf(pages=4))
    assert r.status_code == 400 and "4 pages" in r.json()["detail"]


def test_giant_page_is_rendered_within_the_pixel_limit(tmp_path):
    path = tmp_path / "giant.pdf"
    path.write_bytes(_pdf(size=(14400, 14400)))  # 200 x 200 inches: 900 megapixels at 150 dpi
    (number, image), = PDFProcessor(dpi=150).iter_pages(path)
    assert image.shape[0] * image.shape[1] <= settings.max_page_pixels


def test_tall_thin_page_preview_is_within_the_pixel_limit(tmp_path):
    path = tmp_path / "thin.pdf"
    path.write_bytes(_pdf(size=(3, 14400)))
    jpeg = PDFProcessor.render_preview(path, 1)
    pix = fitz.Pixmap(jpeg)
    assert pix.width * pix.height <= settings.max_page_pixels


def test_unchecked_image_is_never_decoded(tmp_path):
    from app.services.pdf_processor import ImageProcessor
    path = tmp_path / "bomb.png"
    path.write_bytes(_png_header_only(50_000, 50_000))
    with pytest.raises(UnsafeUpload):
        ImageProcessor().extract_all_pages(path)
    with pytest.raises(UnsafeUpload):
        validate_upload(path)


def test_no_website_may_call_the_api_from_a_browser():
    r = client.options("/api/v1/auth/login", headers={
        "Origin": "https://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in {k.lower() for k in r.headers}


def test_failure_details_stay_in_the_server_log(monkeypatch):
    job = str(uuid.uuid4())
    auth.record_job(job, "alice")

    class Failed:
        state = "FAILURE"
        info = RuntimeError(r"cannot open C:\Users\someone\uploads\secret-name.pdf")
    monkeypatch.setattr("celery.result.AsyncResult", lambda job_id: Failed())
    body = client.get(f"/api/v1/status/{job}").json()
    assert body["status"] == "failed" and "secret-name" not in str(body)
