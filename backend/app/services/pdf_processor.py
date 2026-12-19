"""PDF processing service — extracts pages as images using PyMuPDF."""
from __future__ import annotations
import logging
import math
from pathlib import Path
from typing import Dict, Iterable, Iterator, Tuple
import numpy as np

from config.settings import settings

logger = logging.getLogger(__name__)

# What each allowed image type starts with. The content must match the file extension.
_IMAGE_SIGNATURES = {
    ".png": (b"\x89PNG\r\n\x1a\n",),
    ".jpg": (b"\xff\xd8\xff",),
    ".jpeg": (b"\xff\xd8\xff",),
    ".tif": (b"II*\x00", b"MM\x00*"),
    ".tiff": (b"II*\x00", b"MM\x00*"),
    ".bmp": (b"BM",),
    ".webp": (b"RIFF",),
}
_PIL_FORMATS = {".png": "PNG", ".jpg": "JPEG", ".jpeg": "JPEG", ".tif": "TIFF", ".tiff": "TIFF",
                ".bmp": "BMP", ".webp": "WEBP"}


class UnsafeUpload(ValueError):
    """The file is not what its name says, or is too big to process safely."""


def validate_upload(path: Path) -> None:
    """Check an uploaded file before any detector opens it. Raises UnsafeUpload."""
    suffix = path.suffix.lower()
    with open(path, "rb") as f:
        head = f.read(16)
    if suffix == ".pdf":
        _validate_pdf(path, head)
        return
    if suffix not in _IMAGE_SIGNATURES or not head.startswith(_IMAGE_SIGNATURES[suffix]):
        raise UnsafeUpload(f"This file is not a valid {suffix} image.")
    if suffix == ".webp" and head[8:12] != b"WEBP":
        raise UnsafeUpload("This file is not a valid .webp image.")
    # Reads only the header, with no other format allowed, to learn the size without decoding.
    from PIL import Image
    try:
        with Image.open(path, formats=[_PIL_FORMATS[suffix]]) as im:
            width, height = im.size
    except Image.DecompressionBombError:
        raise UnsafeUpload(f"The image is larger than the limit of {settings.max_image_pixels:,} pixels.") from None
    except Exception:  # Pillow raises many types for broken files
        raise UnsafeUpload(f"This file is not a valid {suffix} image.") from None
    if width * height > settings.max_image_pixels:
        raise UnsafeUpload(f"The image is {width}x{height} pixels; the limit is "
                           f"{settings.max_image_pixels:,} pixels.")


def _validate_pdf(path: Path, head: bytes) -> None:
    import fitz
    if b"%PDF-" not in head:
        raise UnsafeUpload("This file is not a valid PDF.")
    try:
        doc = fitz.open(str(path), filetype="pdf")
    except Exception:
        raise UnsafeUpload("This file is not a valid PDF.") from None
    with doc:
        if doc.needs_pass:
            raise UnsafeUpload("This PDF is password-protected. Remove the password and upload it again.")
        if doc.page_count == 0:
            raise UnsafeUpload("This PDF has no pages.")
        if doc.page_count > settings.max_pages:
            raise UnsafeUpload(f"This PDF has {doc.page_count} pages; the limit is {settings.max_pages}.")


_MAX_PAGE_SIDE = 10_000  # pixels; JPEG cannot go past 65,500, and a strip this long is no real page


def _safe_zoom(rect, zoom: float) -> float:
    """Lower the zoom when a page would render to more than max_page_pixels, or too long a side."""
    width, height = max(rect.width, 1.0), max(rect.height, 1.0)
    area = width * height * zoom * zoom
    if area > settings.max_page_pixels:
        zoom *= math.sqrt(settings.max_page_pixels / area) * 0.99  # margin: sizes round up
    return min(zoom, _MAX_PAGE_SIDE / max(width, height))


class PDFProcessor:
    """Wraps PyMuPDF (fitz) to extract pages as numpy BGR arrays."""

    def __init__(self, dpi: int = 150) -> None:
        self.dpi = dpi
        self._zoom = dpi / 72.0  # PyMuPDF default is 72 DPI

    def get_metadata(self, pdf_path: Path) -> dict:
        import fitz
        doc = fitz.open(str(pdf_path))
        meta = doc.metadata or {}
        meta["page_count"] = doc.page_count
        doc.close()
        return meta

    def iter_pages(self, pdf_path: Path) -> Iterator[Tuple[int, np.ndarray]]:
        """Yield (1-based page number, BGR image array) for each page."""
        import fitz
        doc = fitz.open(str(pdf_path))

        try:
            for idx in range(doc.page_count):
                page = doc.load_page(idx)
                zoom = _safe_zoom(page.rect, self._zoom)
                pix = page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False)
                img_array = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.height, pix.width, 3)
                import cv2
                bgr = cv2.cvtColor(img_array, cv2.COLOR_RGB2BGR)
                yield idx + 1, bgr
        finally:
            doc.close()

    def extract_all_pages(self, pdf_path: Path) -> Dict[int, np.ndarray]:
        """Return dict of {page_number: BGR image}."""
        return dict(self.iter_pages(pdf_path))

    def get_page_count(self, pdf_path: Path) -> int:
        import fitz
        doc = fitz.open(str(pdf_path))
        count = doc.page_count
        doc.close()
        return count

    @staticmethod
    def render_preview(pdf_path: Path, page_number: int, width: int = 400) -> bytes:
        """Return one page (1-based) as a small JPEG."""
        import fitz
        with fitz.open(str(pdf_path)) as doc:
            if not 1 <= page_number <= doc.page_count:
                raise IndexError(page_number)
            page = doc[page_number - 1]
            zoom = _safe_zoom(page.rect, width / max(page.rect.width, 1.0))
            return page.get_pixmap(matrix=fitz.Matrix(zoom, zoom), alpha=False).tobytes("jpeg")

    @staticmethod
    def save_without_pages(pdf_path: Path, page_numbers: Iterable[int], out_path: Path) -> None:
        """Write a copy of the PDF without the given 1-based pages. The source file is not changed."""
        import fitz
        with fitz.open(str(pdf_path)) as doc:
            doc.delete_pages([p - 1 for p in sorted(set(page_numbers))])
            doc.save(str(out_path), garbage=3, deflate=True)


class ImageProcessor:
    """Handles single image files (PNG, JPEG, TIFF) as single-page documents."""

    SUPPORTED_EXTENSIONS = {".png", ".jpg", ".jpeg", ".tiff", ".tif", ".bmp", ".webp"}

    def extract_all_pages(self, image_path: Path) -> Dict[int, np.ndarray]:
        import cv2
        validate_upload(image_path)  # also checked at upload; never decode an unchecked image
        img = cv2.imread(str(image_path))
        if img is None:
            raise ValueError(f"Cannot read image: {image_path}")
        return {1: img}

    def get_metadata(self, image_path: Path) -> dict:
        return {"page_count": 1, "format": image_path.suffix.lower()}
