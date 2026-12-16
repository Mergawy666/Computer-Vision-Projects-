"""Reference card -> homography + camera position -> segmentation -> size in cm -> ripeness grade."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Union

import cv2
import numpy as np

from .calibrate import REFERENCES, Calibration, find_reference, locate_camera, manual_calibration
from .camera import focal_px
from .config import PROFILES, Config, RipenessProfile
from .grade import Grade, grade, white_balance
from .measure import Measurement, measure
from .segment import segment


class CalibrationError(RuntimeError):
    pass


@dataclass
class Item:
    contour: np.ndarray
    size: Measurement
    grade: Grade
    flags: List[str] = field(default_factory=list)

    @property
    def length_cm(self) -> float:
        return self.size.length_mm / 10

    @property
    def width_cm(self) -> float:
        return self.size.width_mm / 10

    @property
    def measured(self) -> bool:
        return CUT_OFF not in self.flags

    @property
    def centre_px(self) -> np.ndarray:
        return self.size.box_px.mean(axis=0)


CUT_OFF = "cut off by the image border"


@dataclass
class SizeResult:
    items: List[Item]
    calibration: Calibration
    scale: float                          # factor applied to the input photo (<= 1)
    image: np.ndarray                     # the (possibly down-scaled) photo that was analysed
    mask: np.ndarray                      # produce mask, 255 = accepted item
    distance: np.ndarray                  # colour distance to the background (what Otsu sees)
    threshold: float
    cfg: Config

    @property
    def measured(self) -> List[Item]:
        return [i for i in self.items if i.measured]


class FruitSizer:
    def __init__(self, cfg: Optional[Config] = None, profile: Union[str, RipenessProfile] = "default"):
        self.cfg = cfg or Config()
        self.profile = PROFILES[profile] if isinstance(profile, str) else profile

    def measure(self, image: np.ndarray, reference: str = "card", px_per_mm: Optional[float] = None,
                focal_35mm: Optional[float] = None, focal_source: str = "given") -> SizeResult:
        """Measure every item. ``focal_35mm`` is the 35 mm equivalent focal length (from EXIF, if known)."""
        cfg = self.cfg
        h, w = image.shape[:2]
        scale = min(1.0, cfg.max_dim / float(max(h, w)))
        img = cv2.resize(image, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA) if scale < 1 else image.copy()

        # 1. planar calibration from the reference object (or a manual value)
        if px_per_mm is not None:
            photo_mm = max(h, w) / px_per_mm if px_per_mm > 0 else 0
            if not 30 <= photo_mm <= 5000:
                raise CalibrationError(f"{px_per_mm} px/mm cannot be right: the photo would be {photo_mm:.0f} mm wide")
            calib = manual_calibration(px_per_mm * scale)
        else:
            if reference not in REFERENCES:
                raise CalibrationError("give a reference ('card' or 'a4') or --px-per-mm")
            calib = find_reference(img, reference, cfg)
            if calib is None:
                raise CalibrationError(f"could not find the {reference.upper()} reference in the photo "
                                       f"(fully visible, good contrast?) - or pass --px-per-mm")

        # 2. where was the camera? (needed to correct for the height of the produce)
        if cfg.correct_height:
            if cfg.camera_height_mm:
                f, source = cfg.camera_height_mm * calib.px_per_mm, "camera height"
            elif focal_35mm:
                f, source = focal_px(focal_35mm, img.shape[1], img.shape[0]), focal_source
            else:
                f, source = focal_px(cfg.default_focal_35mm, img.shape[1], img.shape[0]), "assumed"
            locate_camera(calib, f, img.shape, source)
            if cfg.camera_height_mm:
                calib.camera_height_mm = float(cfg.camera_height_mm)

        # 3. segmentation, leaving out the card (or everything outside the A4 sheet)
        ppm = calib.px_per_mm
        exclude = None
        if calib.polygon is not None:
            poly = np.zeros(img.shape[:2], np.uint8)
            cv2.fillPoly(poly, [np.round(calib.polygon).astype(np.int32)], 255)
            k = np.ones((int(3 * ppm) | 1,) * 2, np.uint8)
            exclude = cv2.dilate(poly, k) if calib.source == "card" else cv2.bitwise_not(cv2.erode(poly, k))
        mask, dist, t, bg = segment(img, ppm, cfg, exclude)

        # 4. size and grade of every blob that can be produce
        balanced = white_balance(img, bg, cfg)
        ih, iw = img.shape[:2]
        items, kept = [], np.zeros_like(mask)
        for c in _item_outlines(mask, cfg.item_close_mm * ppm):
            m = measure(c, calib, cfg)
            if m is None or m.width_mm < cfg.min_size_mm or m.length_mm > cfg.max_size_mm:
                continue
            x, y, bw, bh = cv2.boundingRect(c)
            flags: List[str] = []
            if x <= 1 or y <= 1 or x + bw >= iw - 1 or y + bh >= ih - 1:
                if m.solidity < 0.8 or m.aspect > 5:
                    continue                             # table edge or similar, not a fruit
                flags.append(CUT_OFF)                    # a partly visible item cannot be sized
            elif calib.source == "a4" and (exclude[cv2.dilate(_fill(c, mask.shape), np.ones((5, 5), np.uint8)) > 0] > 0).any():
                flags.append(CUT_OFF)
            if m.solidity < cfg.min_solidity:
                flags.append("concave outline (touching items, or a curved fruit)")
            one = _fill(c, mask.shape)
            g = Grade("n/a") if CUT_OFF in flags else grade(balanced, one, m.raw_width_mm * ppm, self.profile, cfg)
            kept |= one
            items.append(Item(c, m, g, flags))
        items.sort(key=lambda i: float(i.contour[:, 0, 0].mean()))        # numbered from left to right
        return SizeResult(items, calib, scale, img, kept, dist, t, cfg)


def _item_outlines(mask: np.ndarray, close_px: float) -> List[np.ndarray]:
    """One outline per item, with notches closed and fragments of a larger item dropped."""
    k = max(3, int(round(close_px)) | 1)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    out: List[np.ndarray] = []
    hulls: List[np.ndarray] = []
    for c in sorted(cnts, key=cv2.contourArea, reverse=True):
        x, y, w, h = cv2.boundingRect(c)
        if min(w, h) < 4:
            continue
        # a patch of an item cut off from it by a dark spot lies inside the item's convex hull
        if any(cv2.pointPolygonTest(o, (x + w / 2, y + h / 2), False) >= 0 for o in hulls):
            continue
        m = np.zeros((h + 2 * k, w + 2 * k), np.uint8)
        cv2.drawContours(m, [c - [x - k, y - k]], -1, 255, -1)
        closed, _ = cv2.findContours(cv2.morphologyEx(m, cv2.MORPH_CLOSE, kernel), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(closed, key=cv2.contourArea) + [x - k, y - k]
        c = np.clip(c, 0, [mask.shape[1] - 1, mask.shape[0] - 1]).astype(np.int32)
        out.append(c)
        hulls.append(cv2.convexHull(c))
    return out


def _fill(contour: np.ndarray, shape) -> np.ndarray:
    m = np.zeros(shape, np.uint8)
    cv2.drawContours(m, [contour], -1, 255, -1)
    return m
