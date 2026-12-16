"""Unit tests for BlankPageDetector."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import cv2
import numpy as np
import pytest

from backend.app.detectors.blank_page import BlankPageDetector
from backend.app.models.schemas import IssueType


class TestBlankPageDetector:
    def setup_method(self):
        self.detector = BlankPageDetector()

    def test_blank_page_detected(self, blank_page):
        issues = self.detector.detect(blank_page, page_number=1)
        assert len(issues) == 1
        assert issues[0].type == IssueType.blank

    def test_text_page_not_flagged(self, text_page):
        issues = self.detector.detect(text_page, page_number=1)
        assert issues == []

    def test_confidence_between_0_and_1(self, blank_page):
        issues = self.detector.detect(blank_page, page_number=1)
        assert 0.0 <= issues[0].confidence <= 1.0

    @pytest.mark.parametrize("text", ["7", "NOTES", "To my sister"])
    def test_page_with_little_text_is_not_blank(self, blank_page, text):
        """Blank pages can be deleted, so a page with any text must never be called blank."""
        cv2.putText(blank_page, text, (380, 1050), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (60, 60, 60), 1, cv2.LINE_AA)
        assert self.detector.detect(blank_page, page_number=1) == []

    def test_logo_next_to_black_scan_border_is_content(self, blank_page):
        blank_page[-40:] = 5
        cv2.ellipse(blank_page, (400, 1068), (35, 10), 0, 0, 360, (20, 20, 20), -1)
        assert self.detector.detect(blank_page, page_number=1) == []

    @pytest.mark.parametrize("bgr", [(0, 0, 255), (255, 0, 0), (0, 200, 0), (0, 220, 255), (228, 228, 228)],
                             ids=["red", "blue", "green", "yellow", "faint grey"])
    def test_coloured_and_faint_text_is_content(self, bgr):
        img = np.full((1650, 1275, 3), 252, dtype=np.uint8)
        cv2.putText(img, "Chapter heading", (300, 700), cv2.FONT_HERSHEY_SIMPLEX, 1.2, bgr, 2, cv2.LINE_AA)
        assert self.detector.detect(img, page_number=1) == []

    def test_specks_and_yellowed_paper_are_still_blank(self):
        img = np.full((1122, 794, 3), (150, 200, 225), dtype=np.uint8)
        for x, y in ((100, 200), (500, 340), (640, 900)):
            cv2.circle(img, (x, y), 1, (40, 40, 40), -1)
        assert len(self.detector.detect(img, page_number=1)) == 1

    def test_fully_black_page_not_flagged_as_blank(self):
        """A black page is not blank — it has content."""
        img = np.zeros((1122, 794, 3), dtype=np.uint8)
        issues = self.detector.detect(img, page_number=1)
        assert issues == []
