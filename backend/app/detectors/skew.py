"""Skew detector — flags pages scanned at an angle."""
from __future__ import annotations
from typing import List, Optional

import cv2
import numpy as np

from .base import BaseDetector
from ..models.schemas import PageIssue, IssueType, Severity
from config.settings import settings


class SkewDetector(BaseDetector):
    """Finds the rotation at which text rows line up best.

    Summing ink along each row gives sharp peaks only when the rows are level, so the
    sharpest profile over a range of rotations gives the tilt of the page.
    """

    WORK_SIZE = 800

    def __init__(self) -> None:
        super().__init__("skew")
        self.threshold_deg = settings.skew_threshold_degrees
        self.max_angle_deg = settings.skew_max_angle_degrees
        self.min_sharpness = settings.skew_min_sharpness

    def _strokes(self, gray: np.ndarray) -> np.ndarray:
        """Thin dark strokes only: black scanner bed, borders and photos drop out."""
        s = self.WORK_SIZE / max(gray.shape)
        g = cv2.resize(gray, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        hat = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, np.ones((11, 11), np.uint8))
        return (hat > 35).astype(np.float32)

    @staticmethod
    def _sharpness(strokes: np.ndarray, angle: float) -> float:
        h, w = strokes.shape
        side = int(np.hypot(h, w))
        m = np.asarray(cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0), dtype=np.float64)
        m[:, 2] += ((side - w) / 2, (side - h) / 2)
        rows = cv2.warpAffine(strokes, m, (side, side)).sum(axis=1)
        return float(np.square(np.diff(rows)).sum())

    def _calculate_skew_angle(self, gray: np.ndarray) -> Optional[float]:
        """Skew in degrees (positive = clockwise tilt), or None if there are no clear text rows."""
        strokes = self._strokes(gray)
        if strokes.mean() < 0.003:
            return None
        coarse = np.arange(-self.max_angle_deg, self.max_angle_deg + 0.1, 1.0)
        scores = np.array([self._sharpness(strokes, a) for a in coarse])
        best = coarse[int(scores.argmax())]
        fine = np.arange(best - 1, best + 1.01, 0.2)
        fine_scores = [self._sharpness(strokes, a) for a in fine]
        if max(fine_scores) < self.min_sharpness * np.median(scores):
            return None
        return float(fine[int(np.argmax(fine_scores))])

    def detect(self, page_image: np.ndarray, page_number: int, **kwargs) -> List[PageIssue]:
        gray = cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY) if page_image.ndim == 3 else page_image
        angle = self._calculate_skew_angle(gray)

        if angle is None or abs(angle) <= self.threshold_deg:
            return []

        severity = Severity.critical if abs(angle) > 10.0 else Severity.warning
        direction = "clockwise" if angle > 0 else "counter-clockwise"

        return [PageIssue(
            type=IssueType.skew,
            severity=severity,
            description=f"Page is skewed {abs(angle):.1f}° {direction}.",
            location="full_page",
            confidence=min(1.0, 0.5 + abs(angle) / 20.0),
            recommended_action=(
                "Deskew page before OCR or archiving. "
                f"Rotate {abs(angle):.1f}° {'counter-clockwise' if angle > 0 else 'clockwise'} to correct."
            ),
        )]
