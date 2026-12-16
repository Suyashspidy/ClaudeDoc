"""Folded page detector — finds corners that are folded over."""
from __future__ import annotations
from functools import lru_cache
from typing import List, Tuple

import cv2
import numpy as np

from .base import BaseDetector
from ..models.schemas import PageIssue, IssueType, Severity, BoundingBox
from config.settings import settings

# cv2.flip code that moves each corner to the top-left
CORNERS = {"top-left": None, "top-right": 1, "bottom-left": 0, "bottom-right": -1}
WORK_WIDTH = 600  # the page's short side is scaled to this; fold sizes are fractions of it
SAMPLES = 64


@lru_cache(maxsize=4)
def _crease_lines(min_leg: int, max_leg: int):
    """Every candidate crease from (a, 0) on the top edge to (0, b) on the left edge.

    Returns the legs and, for each line, sample coordinates on the line, on its outer
    side (towards the corner) and on its inner side."""
    legs = np.arange(min_leg, max_leg + 1, 2, dtype=np.float32)
    a, b = (v.ravel() for v in np.meshgrid(legs, legs))
    tilt = np.degrees(np.arctan2(b, a))
    keep = (tilt > 25) & (tilt < 65)
    a, b = a[keep, None], b[keep, None]
    t = np.linspace(0.05, 0.95, SAMPLES, dtype=np.float32)[None]
    x, y = a * (1 - t), b * t
    norm = np.hypot(a, b)
    nx, ny = b / norm, a / norm  # unit normal pointing into the page

    def at(offset):
        return (np.rint(y + ny * offset).astype(np.int32).clip(0),
                np.rint(x + nx * offset).astype(np.int32).clip(0))

    return a[:, 0], b[:, 0], [at(o) for o in (-4, -1, 0, 1, 4)]


class FoldedPageDetector(BaseDetector):
    """Looks for a straight diagonal crease that cuts off a page corner.

    The crease shows as a brightness step or a thin dark line running unbroken from one
    page edge to the other, whatever lies behind the fold: black scanner bed, white
    background or the next page. Text, borders and straight page edges do not do that.
    """

    def __init__(self) -> None:
        super().__init__("folded_page")
        self.min_leg = int(settings.fold_min_leg_ratio * WORK_WIDTH)
        self.max_leg = int(settings.fold_max_leg_ratio * WORK_WIDTH)
        self.contrast = settings.fold_min_contrast
        self.min_support = settings.fold_min_support

    def _find_crease(self, corner: np.ndarray) -> Tuple[float, float, float]:
        """Return (support, a, b) of the best crease; support is the fraction of it visible."""
        a, b, coords = _crease_lines(self.min_leg, self.max_leg)
        outer, l0, l1, l2, inner = (corner[c].astype(np.int16) for c in coords)
        line = np.minimum(np.minimum(l0, l1), l2)
        step = inner - outer
        ridge = np.minimum(inner, outer) - line
        support = np.max([(step > self.contrast).mean(1), (step < -self.contrast).mean(1),
                          (ridge > self.contrast).mean(1)], axis=0)
        # In a photo or on rough texture most lines look like creases; a fold has one.
        if np.median(support) > 0.5:
            return 0.0, 0.0, 0.0
        i = int(support.argmax())
        return float(support[i]), float(a[i]), float(b[i])

    def detect(self, page_image: np.ndarray, page_number: int, **kwargs) -> List[PageIssue]:
        gray = cv2.cvtColor(page_image, cv2.COLOR_BGR2GRAY) if page_image.ndim == 3 else page_image
        h, w = gray.shape
        s = WORK_WIDTH / min(h, w)
        small = cv2.resize(gray, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)
        size = self.max_leg + 8

        issues: List[PageIssue] = []
        for name, flip in CORNERS.items():
            view = small if flip is None else cv2.flip(small, flip)
            support, a, b = self._find_crease(view[:size, :size])
            if support < self.min_support:
                continue
            fw, fh = a / s, b / s
            x1 = 0 if "left" in name else w - fw
            y1 = 0 if "top" in name else h - fh
            issues.append(PageIssue(
                type=IssueType.folded,
                severity=Severity.critical if max(a, b) > 0.12 * WORK_WIDTH else Severity.warning,
                description=f"Folded corner detected at {name} ({max(a, b) / WORK_WIDTH:.0%} of the page's short side).",
                location=name,
                confidence=min(1.0, support),
                recommended_action="Unfold the page and rescan. Content may be obscured under the fold.",
                bounding_box=BoundingBox(x1=x1, y1=y1, x2=x1 + fw, y2=y1 + fh),
            ))
        return issues
