"""Unit tests for SkewDetector."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


import cv2
import pytest

from backend.app.detectors.skew import SkewDetector
from backend.app.models.schemas import IssueType
from backend.tests.conftest import _make_page_with_text, _make_skewed_page


class TestSkewDetector:
    def setup_method(self):
        self.detector = SkewDetector()

    def test_clean_page_not_flagged(self, text_page):
        issues = self.detector.detect(text_page, page_number=1)
        assert issues == []

    def test_skewed_page_detected(self, skewed_page):
        issues = self.detector.detect(skewed_page, page_number=1)
        assert len(issues) >= 1
        assert issues[0].type == IssueType.skew

    def test_skew_angle_in_description(self, skewed_page):
        issues = self.detector.detect(skewed_page, page_number=1)
        if issues:
            assert "°" in issues[0].description

    @pytest.mark.parametrize("angle", [-12.0, -4.0, 4.0, 12.0])
    def test_angle_and_direction(self, angle):
        # cv2 rotates counter-clockwise for positive angles; the detector reports clockwise as positive
        gray = cv2.cvtColor(_make_skewed_page(-angle), cv2.COLOR_BGR2GRAY)
        assert self.detector._calculate_skew_angle(gray) == pytest.approx(angle, abs=0.4)

    def test_tilted_page_on_black_bed(self):
        base = _make_page_with_text()
        h, w = base.shape[:2]
        m = cv2.getRotationMatrix2D((w / 2, h / 2), 5, 0.85)
        page = cv2.warpAffine(base, m, (w, h), borderValue=(10, 10, 10))
        assert len(self.detector.detect(page, page_number=1)) == 1

    def test_confidence_range(self, skewed_page):
        issues = self.detector.detect(skewed_page, page_number=1)
        for issue in issues:
            assert 0.0 <= issue.confidence <= 1.0
