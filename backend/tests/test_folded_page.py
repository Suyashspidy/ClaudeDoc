"""Unit tests for FoldedPageDetector."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import cv2
import numpy as np
import pytest

from backend.app.detectors.folded_page import FoldedPageDetector
from backend.app.models.schemas import IssueType
from backend.tests.conftest import _make_page_with_folded_corner


class TestFoldedPageDetector:
    def setup_method(self):
        self.detector = FoldedPageDetector()

    def test_folded_corner_detected(self, folded_page):
        issues = self.detector.detect(folded_page, page_number=3)
        # The bottom-right triangle fold should trigger detection
        fold_issues = [i for i in issues if i.type == IssueType.folded]
        assert len(fold_issues) >= 1

    def test_clean_page_no_fold(self, text_page):
        issues = self.detector.detect(text_page, page_number=1)
        assert issues == []

    @pytest.mark.parametrize("corner", ["top-left", "top-right", "bottom-left", "bottom-right"])
    def test_each_corner(self, corner):
        issues = self.detector.detect(_make_page_with_folded_corner(corner), page_number=1)
        assert [i.location for i in issues] == [corner]

    def test_black_scan_border_is_not_a_fold(self, text_page):
        text_page[:, :30] = 10
        text_page[:25] = 10
        assert self.detector.detect(text_page, page_number=1) == []

    def test_landscape_fold_size_is_relative_to_short_side(self):
        img = np.full((800, 1200, 3), 245, dtype=np.uint8)
        cv2.fillPoly(img, [np.array([[0, 0], [200, 0], [0, 200]])], (60, 60, 60))
        issues = self.detector.detect(img, page_number=1)
        assert len(issues) == 1 and "25% of the page's short side" in issues[0].description

    def test_fold_location_reported(self, folded_page):
        issues = self.detector.detect(folded_page, page_number=3)
        for issue in issues:
            assert issue.location in {"top-left", "top-right", "bottom-left", "bottom-right"}

    def test_bounding_box_present(self, folded_page):
        issues = self.detector.detect(folded_page, page_number=3)
        for issue in issues:
            assert issue.bounding_box is not None
