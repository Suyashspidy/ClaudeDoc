"""API tests for previewing and deleting blank pages."""
import json
import sys
import uuid
from pathlib import Path

import fitz
import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "backend"), str(ROOT)]

from app.main import app  # noqa: E402
from config.settings import settings  # noqa: E402


@pytest.fixture
def job(tmp_path, monkeypatch):
    """A 4-page PDF whose pages 2 and 4 are reported blank."""
    monkeypatch.setattr(settings, "upload_dir", tmp_path / "up")
    monkeypatch.setattr(settings, "report_dir", tmp_path / "rep")
    job_id = str(uuid.uuid4())
    (tmp_path / "up").mkdir()
    (tmp_path / "rep" / job_id).mkdir(parents=True)
    doc = fitz.open()
    for n in range(1, 5):
        page = doc.new_page()
        if n in (1, 3):
            page.insert_text((72, 72), f"text {n}")
    doc.save(tmp_path / "up" / f"{job_id}.pdf")
    pages = [{"page_number": n, "issues": [{"type": "blank"}] if n in (2, 4) else [{"type": "skew"}]}
             for n in range(1, 5)]
    (tmp_path / "rep" / job_id / "report.json").write_text(json.dumps({"total_pages": 4, "pages": pages}))
    return job_id


client = TestClient(app)


def _delete(job_id, pages):
    return client.post(f"/api/v1/document/{job_id}/delete-blank-pages", json={"pages": pages})


def _texts(pdf_bytes):
    with fitz.open(stream=pdf_bytes) as doc:
        return [p.get_text().strip() for p in doc]


def test_deletes_only_selected_pages_and_keeps_original(job):
    original = (settings.upload_dir / f"{job}.pdf").read_bytes()
    assert _texts(_delete(job, [2, 4]).content) == ["text 1", "text 3"]
    assert _texts(_delete(job, [4]).content) == ["text 1", "", "text 3"]
    assert (settings.upload_dir / f"{job}.pdf").read_bytes() == original


@pytest.mark.parametrize("pages", [[1], [2, 3], [99], [0], [-1]])
def test_refuses_pages_not_marked_blank(job, pages):
    assert _delete(job, pages).status_code == 400


def test_rejects_empty_selection_and_unknown_job(job):
    assert _delete(job, []).status_code == 422
    assert _delete(uuid.uuid4(), [2]).status_code == 404
    assert _delete("not-a-job", [2]).status_code == 422


def test_preview(job):
    r = client.get(f"/api/v1/document/{job}/page/1")
    assert r.status_code == 200 and r.content[:2] == b"\xff\xd8"
    assert client.get(f"/api/v1/document/{job}/page/5").status_code == 404
