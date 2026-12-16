"""Blank page detector — identifies pages with no printed or written content."""
from __future__ import annotations
from typing import List

import cv2
import numpy as np

from .base import BaseDetector
from ..models.schemas import PageIssue, IssueType, Severity
from config.settings import settings

WORK_HEIGHT = 1400  # marks are measured at this page height, whatever the scan resolution


class BlankPageDetector(BaseDetector):
    """Calls a page blank only when it holds no mark the size of a printed character.

    Blank pages can be deleted from the document, so a page with a short title or a lone
    page number must never be called blank. Overall darkness cannot separate those from
    an empty yellowed page; looking for individual marks can.
    """

    def __init__(self) -> None:
        super().__init__("blank_page")
        self.min_contrast = settings.blank_page_min_contrast
        self.min_mark_px = settings.blank_page_min_mark_px
        self.dark_cover_level = settings.blank_page_dark_cover_level

    def _content_marks(self, page_image: np.ndarray) -> int:
        """Number of character-sized marks, ignoring specks, stains and scan edges."""
        s = WORK_HEIGHT / max(page_image.shape[:2])
        page = cv2.resize(page_image, None, fx=s, fy=s, interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        channels = cv2.split(page)
        # The brightest channel keeps coloured endpapers light and black covers dark.
        if np.median(np.max(channels, axis=0)) < self.dark_cover_level:
            return -1  # dark cover or inverted page: never blank
        # Red ink is invisible in the red channel and blue ink in the blue one, so check all.
        return max(self._channel_marks(c) for c in channels)

    def _channel_marks(self, g: np.ndarray) -> int:
        h, w = g.shape
        small = cv2.resize(g, (w // 8, h // 8), interpolation=cv2.INTER_AREA)
        background = cv2.resize(cv2.medianBlur(small, 21), (w, h))
        difference = cv2.absdiff(g, background)
        # Next to a black scan border the local background is unreliable, and a mark there
        # merges with the border. Black-hat keeps small dark marks and drops the border.
        hat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((61, 61), np.uint8))
        return max(self._count_marks(difference, edge=0.02), self._count_marks(hat, edge=0.004))

    def _count_marks(self, strength: np.ndarray, edge: float) -> int:
        h, w = strength.shape
        mask = (strength > self.min_contrast).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        marks = 0
        for x, y, cw, ch, area in stats[1:n]:
            if max(cw, ch) < self.min_mark_px or area < 1.5 * self.min_mark_px:
                continue  # speck
            in_margin = (x + cw < 0.08 * w or x > 0.92 * w or y + ch < 0.06 * h or y > 0.94 * h)
            if in_margin and max(cw, ch) > 40 and max(cw, ch) > 8 * min(cw, ch):
                continue  # scan streak or page edge
            if x <= edge * w or y <= edge * h or x + cw >= (1 - edge) * w or y + ch >= (1 - edge) * h:
                continue  # touches the edge of the scan
            marks += 1
        return marks

    def detect(self, page_image: np.ndarray, page_number: int, **kwargs) -> List[PageIssue]:
        if self._content_marks(page_image) != 0:
            return []
        return [PageIssue(
            type=IssueType.blank,
            severity=Severity.info,
            description="Page appears blank: no text or marks found.",
            location="full_page",
            confidence=0.95,
            recommended_action="Keep it if it was intentionally blank, delete it, or rescan if content was expected.",
        )]
