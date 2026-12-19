"""FastAPI route definitions for the ClaudeDoc QA API."""
from __future__ import annotations
import json
import os
import shutil
import tempfile
import uuid
from pathlib import Path

import fitz
from fastapi import APIRouter, Depends, File, HTTPException, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, Response
from starlette.background import BackgroundTask

from app.auth import current_user, forget_job, record_job, require_job_owner
from app.models.schemas import DeleteBlankPagesRequest, IssueType, JobStatus, StatusResponse, UploadResponse
from app.services.pdf_processor import PDFProcessor, UnsafeUpload, validate_upload
from app.worker import process_document
from config.settings import settings

# Every route needs a login; routes for one job also check that the job is the user's.
router = APIRouter(prefix="/api/v1", tags=["QA"], dependencies=[Depends(current_user)])

ALLOWED_TYPES = {
    "application/pdf",
    "image/png",
    "image/jpeg",
    "image/tiff",
    "image/bmp",
    "image/webp",
}
ALLOWED_EXTENSIONS = {".pdf", ".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}


@router.post("/upload", response_model=UploadResponse, summary="Upload a document for QA processing")
async def upload_document(file: UploadFile = File(...), user: str = Depends(current_user)) -> UploadResponse:
    suffix = Path(file.filename).suffix.lower()
    if suffix not in ALLOWED_EXTENSIONS:
        raise HTTPException(status_code=415, detail=f"Unsupported file type: {suffix}")

    file_size = 0
    job_id = str(uuid.uuid4())
    upload_path = settings.upload_dir / f"{job_id}{suffix}"

    with open(upload_path, "wb") as out:
        while chunk := await file.read(1024 * 1024):  # 1 MB chunks
            file_size += len(chunk)
            if file_size > settings.max_upload_size_mb * 1024 * 1024:
                upload_path.unlink(missing_ok=True)
                raise HTTPException(status_code=413, detail="File exceeds maximum allowed size.")
            out.write(chunk)

    try:
        await run_in_threadpool(validate_upload, upload_path)
    except UnsafeUpload as exc:
        upload_path.unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail=str(exc))
    except BaseException:
        upload_path.unlink(missing_ok=True)
        raise

    # The caller never sees this job ID if anything below fails, so nothing may be left behind.
    try:
        record_job(job_id, user)  # before dispatch: in eager mode the task runs right here
        process_document.apply_async(args=[job_id, str(upload_path)], task_id=job_id)
    except Exception:
        upload_path.unlink(missing_ok=True)
        shutil.rmtree(settings.report_dir / job_id, ignore_errors=True)
        forget_job(job_id)
        raise

    return UploadResponse(
        job_id=job_id,
        filename=file.filename,
        status=JobStatus.pending,
        message="Document queued for processing.",
    )


@router.get("/status/{job_id}", response_model=StatusResponse, summary="Get job processing status")
async def get_status(job_id: uuid.UUID, user: str = Depends(current_user)) -> StatusResponse:
    require_job_owner(job_id, user)
    job_id = str(job_id)
    from celery.result import AsyncResult
    result = AsyncResult(job_id)

    if result.state == "PENDING":
        return StatusResponse(job_id=job_id, status=JobStatus.pending, progress=0, message="Waiting in queue…")
    if result.state == "PROGRESS":
        meta = result.info or {}
        return StatusResponse(job_id=job_id, status=JobStatus.processing, progress=meta.get("progress", 0), message=meta.get("message", "Processing…"))
    if result.state == "SUCCESS":
        return StatusResponse(job_id=job_id, status=JobStatus.completed, progress=100, message="Processing complete.")
    if result.state == "FAILURE":
        # The exception text can hold file paths; it is in the server log, not in the response.
        return StatusResponse(job_id=job_id, status=JobStatus.failed, progress=0, message="Processing failed.",
                              error="The document could not be processed. The server log has the details.")

    return StatusResponse(job_id=job_id, status=JobStatus.processing, progress=0, message=result.state)


@router.get("/report/{job_id}", summary="Get the full JSON QA report")
async def get_report(job_id: uuid.UUID, user: str = Depends(current_user)) -> JSONResponse:
    require_job_owner(job_id, user)
    return JSONResponse(content=_read_report(job_id))


@router.get("/report/{job_id}/pdf", summary="Download the PDF QA report")
async def download_pdf_report(job_id: uuid.UUID, user: str = Depends(current_user)) -> FileResponse:
    require_job_owner(job_id, user)
    pdf_path = settings.report_dir / str(job_id) / "qa_report.pdf"
    if not pdf_path.exists():
        raise HTTPException(status_code=404, detail="PDF report not found.")
    return FileResponse(str(pdf_path), media_type="application/pdf", filename=f"qa_report_{job_id}.pdf")


@router.get("/report/{job_id}/page/{page_num}", summary="Get an annotated page thumbnail")
async def get_annotated_page(job_id: uuid.UUID, page_num: int, user: str = Depends(current_user)) -> FileResponse:
    require_job_owner(job_id, user)
    thumb_path = settings.report_dir / str(job_id) / "thumbnails" / f"page_{page_num}_annotated.jpg"
    if not thumb_path.exists():
        raise HTTPException(status_code=404, detail=f"Annotated page {page_num} not found.")
    return FileResponse(str(thumb_path), media_type="image/jpeg")


_NO_PDF = HTTPException(status_code=404, detail="No uploaded PDF for this job.")


def _uploaded_pdf(job_id: uuid.UUID) -> Path:
    path = settings.upload_dir / f"{job_id}.pdf"
    if not path.exists():
        raise _NO_PDF
    return path


def _read_report(job_id: object) -> dict:
    try:
        return json.loads((settings.report_dir / str(job_id) / "report.json").read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        raise HTTPException(status_code=404, detail="Report not found. Job may still be processing.")


# Plain `def` endpoints: FastAPI runs them in a thread, so PDF work does not block the server.
@router.get("/document/{job_id}/page/{page_num}", summary="Get a small preview of an uploaded page")
def preview_page(job_id: uuid.UUID, page_num: int, user: str = Depends(current_user)) -> Response:
    require_job_owner(job_id, user)
    try:
        jpeg = PDFProcessor.render_preview(_uploaded_pdf(job_id), page_num)
    except IndexError:
        raise HTTPException(status_code=404, detail=f"Page {page_num} not found.")
    except fitz.FileNotFoundError:  # the job was deleted after the check
        raise _NO_PDF
    return Response(jpeg, media_type="image/jpeg")


@router.post("/document/{job_id}/delete-blank-pages", summary="Get a copy of the PDF without chosen blank pages")
def delete_blank_pages(job_id: uuid.UUID, request: DeleteBlankPagesRequest,
                       user: str = Depends(current_user)) -> FileResponse:
    """The uploaded file is kept unchanged. Only pages the report marked blank can be deleted."""
    require_job_owner(job_id, user)
    pdf_path = _uploaded_pdf(job_id)
    report = _read_report(job_id)
    blank = {p["page_number"] for p in report["pages"]
             if any(i["type"] == IssueType.blank.value for i in p["issues"])}
    not_blank = sorted(set(request.pages) - blank)
    if not_blank:
        raise HTTPException(status_code=400, detail=f"Not marked blank, so not deleted: {not_blank}")
    if len(set(request.pages)) >= report["total_pages"]:
        raise HTTPException(status_code=400, detail="Every page is blank; a PDF needs at least one page.")
    # Sent from a temporary file, so large PDFs are not held in memory.
    fd, name = tempfile.mkstemp(suffix=".pdf")
    os.close(fd)
    out = Path(name)
    try:
        PDFProcessor.save_without_pages(pdf_path, request.pages, out)
    except Exception as exc:
        out.unlink(missing_ok=True)
        if isinstance(exc, fitz.FileNotFoundError):  # the job was deleted after the check
            raise _NO_PDF
        raise
    return FileResponse(
        out, media_type="application/pdf", filename=f"{job_id}_without_blanks.pdf",
        background=BackgroundTask(out.unlink, missing_ok=True),
    )


@router.delete("/job/{job_id}", summary="Delete a job and its files")
async def delete_job(job_id: uuid.UUID, user: str = Depends(current_user)) -> dict:
    require_job_owner(job_id, user)
    job_id = str(job_id)
    # Files first, ownership last: if this stops halfway, the owner can simply delete again.
    shutil.rmtree(settings.report_dir / job_id, ignore_errors=True)
    for f in settings.upload_dir.glob(f"{job_id}.*"):
        f.unlink(missing_ok=True)
    forget_job(job_id)

    return {"job_id": job_id, "deleted": True}
