"""Refine the image center of the printed concentric-ring target."""

from collections.abc import Sequence
from math import ceil, cos, floor, hypot, isfinite, radians, sin, sqrt
from typing import NamedTuple

import cv2
import numpy as np


class _Ellipse(NamedTuple):
    x: float
    y: float
    width: float
    height: float
    angle: float

    @property
    def diameter(self) -> float:
        return sqrt(self.width * self.height)


def _fit_ellipse(contour: np.ndarray) -> _Ellipse | None:
    if len(contour) < 12:
        return None
    (x, y), (width, height), angle = cv2.fitEllipse(contour)
    if width < 8 or height < 8:
        return None

    points = contour[::max(1, len(contour) // 80), 0].astype(np.float32)
    dx, dy = points[:, 0] - x, points[:, 1] - y
    rotation = radians(angle)
    normal_x = (cos(rotation) * dx + sin(rotation) * dy) * (2 / width)
    normal_y = (-sin(rotation) * dx + cos(rotation) * dy) * (2 / height)
    residuals = np.hypot(normal_x, normal_y) - 1
    if np.mean(residuals ** 2) > 0.028 ** 2:
        return None
    return _Ellipse(x, y, width, height, angle)


def _find_bands(mask, center_x, center_y, box_width, box_height):
    """Yield the paired outside and inside boundaries of each dark band."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_NONE)
    if hierarchy is None:
        return
    height, width = mask.shape
    diameter = min(box_width, box_height)
    for index, (_, _, child, parent) in enumerate(hierarchy[0]):
        if parent >= 0 or child < 0:
            continue
        contour = contours[index]
        bx, by, bw, bh = cv2.boundingRect(contour)
        if not (0.54 * box_width <= bw <= 1.18 * box_width
                and 0.54 * box_height <= bh <= 1.18 * box_height):
            continue
        if bx <= 1 or by <= 1 or bx + bw >= width - 1 or by + bh >= height - 1:
            continue
        if hypot(bx + bw / 2 - center_x, by + bh / 2 - center_y) > 0.12 * diameter:
            continue

        outer = _fit_ellipse(contour)
        inner = _fit_ellipse(contours[child])
        if outer is None or inner is None:
            continue
        if not 0.83 <= inner.diameter / outer.diameter <= 1.01:
            continue
        if hypot(outer.x - inner.x, outer.y - inner.y) > 0.025 * diameter:
            continue
        yield outer, inner, bw, bh


def _mean_ellipse(band):
    outer, inner, _, _ = band
    return _Ellipse((outer.x + inner.x) / 2, (outer.y + inner.y) / 2,
                    (outer.width + inner.width) / 2, (outer.height + inner.height) / 2,
                    outer.angle)


_ANGLES = np.linspace(0, 2 * np.pi, 48, endpoint=False, dtype=np.float32)
_UNIT_X = np.cos(_ANGLES)
_UNIT_Y = np.sin(_ANGLES)


def _samples_on_ellipse(gray: np.ndarray, ellipse: _Ellipse):
    x, y, width, height, angle = ellipse
    rotation = radians(angle)
    dx = _UNIT_X * (width / 2)
    dy = _UNIT_Y * (height / 2)
    xx = x + cos(rotation) * dx - sin(rotation) * dy
    yy = y + sin(rotation) * dx + cos(rotation) * dy
    return cv2.remap(gray, xx[None, :], yy[None, :], cv2.INTER_LINEAR)[0].astype(np.int16)


def _has_light_gap(gray: np.ndarray, outer: _Ellipse, inner: _Ellipse) -> bool:
    gap = _Ellipse((outer.x + inner.x) / 2, (outer.y + inner.y) / 2,
                   (outer.width + inner.width) / 2, (outer.height + inner.height) / 2,
                   outer.angle)
    outer_ink = _samples_on_ellipse(gray, outer)
    inner_ink = _samples_on_ellipse(gray, inner._replace(angle=outer.angle))
    gap_light = _samples_on_ellipse(gray, gap)
    return bool(np.median(gap_light - np.maximum(outer_ink, inner_ink)) >= 7)


def refine_ring_center(frame: np.ndarray, box: Sequence[float]) -> tuple[float, float] | None:
    """Fit closed concentric print boundaries inside a model box in original image pixels."""
    left, top, right, bottom = map(float, box)
    height, width = frame.shape[:2]
    if not all(isfinite(value) for value in (left, top, right, bottom)):
        return None
    if left <= 1 or top <= 1 or right >= width - 1 or bottom >= height - 1:
        return None
    box_width, box_height = right - left, bottom - top
    if min(box_width, box_height) < 32:
        return None

    x0 = max(0, floor(left - 0.16 * box_width))
    y0 = max(0, floor(top - 0.16 * box_height))
    x1 = min(width, ceil(right + 0.16 * box_width))
    y1 = min(height, ceil(bottom + 0.16 * box_height))
    gray = cv2.cvtColor(frame[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    scale_x = scale_y = 1.0
    if max(gray.shape) > 320:
        region_height, region_width = gray.shape
        scale = 320 / max(gray.shape)
        gray = cv2.resize(gray, (max(1, round(region_width * scale)),
                                 max(1, round(region_height * scale))), interpolation=cv2.INTER_AREA)
        scale_x, scale_y = gray.shape[1] / region_width, gray.shape[0] / region_height
    center_x = ((left + right) / 2 - x0) * scale_x
    center_y = ((top + bottom) / 2 - y0) * scale_y
    box_width *= scale_x
    box_height *= scale_y
    diameter = min(box_width, box_height)

    window = max(9, min(37, round(diameter * 0.12) | 1))
    mask = cv2.adaptiveThreshold(gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                 cv2.THRESH_BINARY_INV, window, 9)
    bands = sorted(_find_bands(mask, center_x, center_y, box_width, box_height),
                   key=lambda band: band[0].diameter, reverse=True)
    for index, band in enumerate(bands):
        _, _, band_width, band_height = band
        if band_width < 0.82 * box_width or band_height < 0.82 * box_height:
            break
        outer = _mean_ellipse(band)
        matches = [outer]
        for candidate in bands[index + 1:]:
            inner = _mean_ellipse(candidate)
            if not 0.72 <= inner.diameter / outer.diameter <= 0.94:
                continue
            if hypot(outer.x - inner.x, outer.y - inner.y) > 0.035 * diameter:
                continue
            if abs(outer.width / outer.height - inner.width / inner.height) > 0.09:
                continue
            if _has_light_gap(gray, outer, inner):
                matches.append(inner)
        if len(matches) >= 2:
            center = np.median([(ellipse.x, ellipse.y) for ellipse in matches], axis=0)
            return (float((center[0] + 0.5) / scale_x + x0 - 0.5),
                    float((center[1] + 0.5) / scale_y + y0 - 0.5))
    return None
