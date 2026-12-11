"""High-FPS local binary segmentation, morphological cleaning, geometry extraction,
and temporal tracking for Level 3.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .grounder import GroundingResult, VisionGrounder


@dataclass
class MaskGeometry:
    """Spatial geometry computed directly from a cleaned binary segmentation mask."""

    centroid_px: Optional[List[float]]
    centroid_norm: Optional[List[float]]
    bbox: Optional[List[int]]
    orientation_deg: Optional[float]
    area_px: int
    area_pct: float
    contour: Optional[np.ndarray] = None


def clean_binary_mask(
    raw_mask: np.ndarray,
    expected_center: Optional[Tuple[float, float]] = None,
    expected_area: Optional[float] = None,
    min_area_px: int = 30,
    max_center_dist_px: Optional[float] = None,
) -> np.ndarray:
    """Clean a raw binary mask via morphological open/close and connected-component selection."""
    if raw_mask is None or raw_mask.size == 0:
        return np.zeros((1, 1), dtype=np.uint8)

    mask_u8 = (raw_mask > 0).astype(np.uint8) * 255
    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    opened = cv2.morphologyEx(mask_u8, cv2.MORPH_OPEN, open_kernel)
    closed = cv2.morphologyEx(opened, cv2.MORPH_CLOSE, close_kernel)

    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(closed, connectivity=8)
    if num_labels <= 1:
        return np.zeros_like(closed)

    best_idx = -1
    best_score = -1.0

    for idx in range(1, num_labels):
        area = float(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area_px:
            continue

        cx, cy = float(centroids[idx][0]), float(centroids[idx][1])
        if expected_center is not None:
            dist = math.hypot(cx - expected_center[0], cy - expected_center[1])
            if max_center_dist_px is not None and dist > max_center_dist_px:
                continue
            dist_factor = 1.0 / (1.0 + 0.025 * dist)
        else:
            dist_factor = 1.0

        area_factor = 1.0
        if expected_area is not None and expected_area > 0:
            ratio = area / expected_area
            if ratio < 0.15 or ratio > 4.5:
                continue
            area_factor = 1.0 / (1.0 + abs(math.log(max(ratio, 1e-4))))

        score = area * dist_factor * area_factor
        if score > best_score:
            best_score = score
            best_idx = idx

    if best_idx == -1:
        return np.zeros_like(closed)

    out = np.zeros_like(closed)
    out[labels == best_idx] = 255
    return out


def extract_mask_geometry(mask: np.ndarray) -> MaskGeometry:
    """Compute centroid, tight AABB, area, and principal-axis orientation directly from a binary mask."""
    h, w = mask.shape[:2]
    area_px = int(cv2.countNonZero(mask))
    if area_px <= 0:
        return MaskGeometry(
            centroid_px=None,
            centroid_norm=None,
            bbox=None,
            orientation_deg=None,
            area_px=0,
            area_pct=0.0,
            contour=None,
        )

    m = cv2.moments(mask, binaryImage=True)
    if m["m00"] <= 1e-9:
        return MaskGeometry(
            centroid_px=None,
            centroid_norm=None,
            bbox=None,
            orientation_deg=None,
            area_px=0,
            area_pct=0.0,
            contour=None,
        )

    cx = float(m["m10"] / m["m00"])
    cy = float(m["m01"] / m["m00"])
    mu20 = float(m["mu20"])
    mu02 = float(m["mu02"])
    mu11 = float(m["mu11"])

    if abs(mu20 - mu02) < 1e-9 and abs(mu11) < 1e-9:
        angle_deg = 0.0
    else:
        angle_deg = math.degrees(0.5 * math.atan2(2.0 * mu11, mu20 - mu02))

    bx, by, bw, bh = cv2.boundingRect(mask)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    main_contour = max(contours, key=cv2.contourArea) if contours else None

    return MaskGeometry(
        centroid_px=[round(cx, 2), round(cy, 2)],
        centroid_norm=[round(cx / w, 5), round(cy / h, 5)],
        bbox=[int(bx), int(by), int(bw), int(bh)],
        orientation_deg=round(angle_deg, 2),
        area_px=area_px,
        area_pct=round(100.0 * area_px / float(w * h), 4),
        contour=main_contour,
    )


class _AppearanceModel:
    """Fast Lab + HSV foreground-vs-background appearance model learned from a grounded ROI."""

    def __init__(self) -> None:
        self.fg_lab: Optional[np.ndarray] = None
        self.fg_std: Optional[np.ndarray] = None
        self.bg_lab: Optional[np.ndarray] = None
        self.fg_sat_median: float = 0.0
        self.fg_hue_median: float = 0.0
        self.use_hue: bool = False
        self.ref_area_px: float = 0.0
        self.ref_size_px: Tuple[float, float] = (40.0, 40.0)

    def is_ready(self) -> bool:
        return self.fg_lab is not None

    def fit_from_bbox(self, frame_bgr: np.ndarray, bbox_xywh: Tuple[int, int, int, int]) -> bool:
        h_img, w_img = frame_bgr.shape[:2]
        x, y, w, h = bbox_xywh
        x0 = max(0, x)
        y0 = max(0, y)
        x1 = min(w_img, x + w)
        y1 = min(h_img, y + h)
        if x1 - x0 < 6 or y1 - y0 < 6:
            return False

        # Core foreground patch (central 60% of grounded box to minimize background bleed)
        pad_x = max(1, int(0.18 * (x1 - x0)))
        pad_y = max(1, int(0.18 * (y1 - y0)))
        fx0, fy0 = min(x1 - 2, x0 + pad_x), min(y1 - 2, y0 + pad_y)
        fx1, fy1 = max(fx0 + 2, x1 - pad_x), max(fy0 + 2, y1 - pad_y)

        # Surrounding background ring
        ring_pad_x = max(12, int(0.6 * w))
        ring_pad_y = max(12, int(0.6 * h))
        ox0 = max(0, x0 - ring_pad_x)
        oy0 = max(0, y0 - ring_pad_y)
        ox1 = min(w_img, x1 + ring_pad_x)
        oy1 = min(h_img, y1 + ring_pad_y)

        patch_bgr = frame_bgr[oy0:oy1, ox0:ox1]
        patch_lab = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
        patch_hsv = cv2.cvtColor(patch_bgr, cv2.COLOR_BGR2HSV)

        fg_mask_local = np.zeros((oy1 - oy0, ox1 - ox0), dtype=bool)
        fg_mask_local[fy0 - oy0 : fy1 - oy0, fx0 - ox0 : fx1 - ox0] = True

        bg_mask_local = np.ones_like(fg_mask_local)
        bx0 = max(0, x0 - ox0 - 4)
        by0 = max(0, y0 - oy0 - 4)
        bx1 = min(ox1 - ox0, x1 - ox0 + 4)
        by1 = min(oy1 - oy0, y1 - oy0 + 4)
        bg_mask_local[by0:by1, bx0:bx1] = False

        fg_pixels_lab = patch_lab[fg_mask_local]
        if fg_pixels_lab.shape[0] < 9:
            return False

        self.fg_lab = np.median(fg_pixels_lab, axis=0)
        self.fg_std = np.maximum(np.std(fg_pixels_lab, axis=0), 10.0)

        bg_pixels_lab = patch_lab[bg_mask_local]
        if bg_pixels_lab.shape[0] >= 16:
            self.bg_lab = np.median(bg_pixels_lab, axis=0)
        else:
            self.bg_lab = np.median(
                cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).reshape(-1, 3).astype(np.float32),
                axis=0,
            )

        fg_pixels_hsv = patch_hsv[fg_mask_local]
        self.fg_sat_median = float(np.median(fg_pixels_hsv[:, 1]))
        self.fg_hue_median = float(np.median(fg_pixels_hsv[:, 0]))
        self.use_hue = self.fg_sat_median >= 55.0

        self.ref_size_px = (float(w), float(h))
        if self.ref_area_px <= 0:
            self.ref_area_px = float(w * h) * 0.65
        return True

    def segment_roi(
        self,
        frame_bgr: np.ndarray,
        roi_xyxy: Tuple[int, int, int, int],
    ) -> np.ndarray:
        """Compute raw binary foreground mask inside roi_xyxy."""
        rx0, ry0, rx1, ry1 = roi_xyxy
        roi_bgr = frame_bgr[ry0:ry1, rx0:rx1]
        roi_lab = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

        # Normalized color distance to foreground vs local background
        d_fg = np.linalg.norm((roi_lab - self.fg_lab) / np.maximum(self.fg_std * 1.4, 18.0), axis=2)
        d_bg = np.linalg.norm((roi_lab - self.bg_lab) / np.maximum(self.fg_std * 1.4, 18.0), axis=2)

        fg_match = (d_fg < 2.2) & ((d_fg < d_bg * 0.92) | (np.linalg.norm(roi_lab - self.bg_lab, axis=2) > 20.0))

        if self.use_hue:
            roi_hsv = cv2.cvtColor(roi_bgr, cv2.COLOR_BGR2HSV)
            hue = roi_hsv[:, :, 0].astype(np.float32)
            sat = roi_hsv[:, :, 1].astype(np.float32)
            dh = np.abs(hue - self.fg_hue_median)
            dh = np.minimum(dh, 180.0 - dh)
            fg_match = fg_match & (dh < 22.0) & (sat > max(35.0, self.fg_sat_median * 0.45))

        return (fg_match.astype(np.uint8)) * 255


class SegmenterTracker:
    """High-FPS segmentation, mask cleaning, geometry extraction, and state tracker."""

    def __init__(
        self,
        grounder: VisionGrounder,
        working_width: int = 640,
        keyframe_interval_ms: float = 1200.0,
        reacquire_grace_frames: int = 2,
        min_area_px: int = 40,
    ) -> None:
        self.grounder = grounder
        self.working_width = int(working_width)
        self.keyframe_interval_ms = float(keyframe_interval_ms)
        self.reacquire_grace_frames = int(reacquire_grace_frames)
        self.min_area_px = int(min_area_px)

        self._appearance = _AppearanceModel()
        self._status: str = "REACQUIRING"
        self._prev_centroid: Optional[Tuple[float, float]] = None
        self._prev_timestamp_ms: Optional[float] = None
        self._velocity_px_s: Tuple[float, float] = (0.0, 0.0)
        self._last_ground_req_ms: float = -1e9
        self._miss_count: int = 0
        self._confirm_count: int = 0
        self._frame_idx: int = 0

    def reset(self) -> None:
        self._appearance = _AppearanceModel()
        self._status = "REACQUIRING"
        self._prev_centroid = None
        self._prev_timestamp_ms = None
        self._velocity_px_s = (0.0, 0.0)
        self._last_ground_req_ms = -1e9
        self._miss_count = 0
        self._confirm_count = 0
        self._frame_idx = 0

    def _resize_to_working(self, frame_bgr: np.ndarray) -> Tuple[np.ndarray, float]:
        h, w = frame_bgr.shape[:2]
        if w <= self.working_width:
            return frame_bgr, 1.0
        scale = float(self.working_width) / float(w)
        resized = cv2.resize(frame_bgr, (self.working_width, int(round(h * scale))), interpolation=cv2.INTER_AREA)
        return resized, scale

    def process_frame(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: float,
        description: str,
        wait_initial_grounding: bool = True,
    ) -> Dict[str, Any]:
        """Process a single BGR frame and return structured mask & spatial metrics."""
        t0 = time.perf_counter()
        work_frame, _ = self._resize_to_working(frame_bgr)
        h_w, w_w = work_frame.shape[:2]

        dt_s = 0.033
        if self._prev_timestamp_ms is not None and timestamp_ms > self._prev_timestamp_ms:
            dt_s = max(0.001, (timestamp_ms - self._prev_timestamp_ms) / 1000.0)

        # 1. Trigger non-blocking async grounding on startup, keyframes, or lost/reacquiring
        need_keyframe = (timestamp_ms - self._last_ground_req_ms) >= self.keyframe_interval_ms
        is_first = not self._appearance.is_ready() and self._frame_idx == 0
        if is_first or self._status in ("LOST", "REACQUIRING") or need_keyframe:
            submitted = self.grounder.request_grounding(
                work_frame,
                timestamp_ms,
                description,
                force=(is_first or self._status == "REACQUIRING"),
            )
            if submitted:
                self._last_ground_req_ms = timestamp_ms
            if is_first and wait_initial_grounding:
                self.grounder.wait_for_pending(timeout_s=0.5)

        # 2. Poll latest async VLM result without blocking
        ground_res, vlm_sync_age_ms, is_fresh = self.grounder.poll_latest()

        search_roi: Optional[Tuple[int, int, int, int]] = None
        expected_center: Optional[Tuple[float, float]] = None

        if is_fresh and ground_res is not None:
            if ground_res.present and ground_res.bbox_norm is not None:
                fit_frame = ground_res.source_frame if ground_res.source_frame is not None else work_frame
                fh, fw = fit_frame.shape[:2]
                bx, by, bw, bh = ground_res.bbox_norm
                fx = int(round(bx * fw))
                fy = int(round(by * fh))
                f_w = max(6, int(round(bw * fw)))
                f_h = max(6, int(round(bh * fh)))
                if not self._appearance.is_ready() or self._status in ("LOST", "REACQUIRING"):
                    self._appearance.fit_from_bbox(fit_frame, (fx, fy, f_w, f_h))

                px = int(round(bx * w_w))
                py = int(round(by * h_w))
                pw = max(6, int(round(bw * w_w)))
                ph = max(6, int(round(bh * h_w)))
                vlm_area = float(pw * ph)
                cur_ref_area = self._appearance.ref_area_px
                vlm_center = (px + 0.5 * pw, py + 0.5 * ph)
                reanchor_stronger_target = (
                    self._prev_centroid is not None
                    and math.hypot(vlm_center[0] - self._prev_centroid[0], vlm_center[1] - self._prev_centroid[1])
                    > max(80.0, 1.5 * max(pw, ph))
                    and cur_ref_area > 0
                    and vlm_area >= 2.2 * cur_ref_area
                )
                if reanchor_stronger_target:
                    self._appearance.ref_area_px = 0.0
                    self._appearance.fit_from_bbox(fit_frame, (fx, fy, f_w, f_h))
                if self._status in ("LOST", "REACQUIRING") or self._prev_centroid is None or reanchor_stronger_target:
                    expected_center = vlm_center
                    pad_x = max(45, int(1.0 * pw))
                    pad_y = max(45, int(1.0 * ph))
                    search_roi = (
                        max(0, px - pad_x),
                        max(0, py - pad_y),
                        min(w_w, px + pw + pad_x),
                        min(h_w, py + ph + pad_y),
                    )
            else:
                # Fresh VLM says target is absent
                if self._status != "TRACKING":
                    self._status = "LOST"
                    self._miss_count = self.reacquire_grace_frames + 1

        # 3. Predict search ROI from local velocity if tracking
        if search_roi is None and self._appearance.is_ready():
            if self._prev_centroid is not None and self._status in ("TRACKING", "REACQUIRING"):
                pred_cx = self._prev_centroid[0] + self._velocity_px_s[0] * min(dt_s, 0.25)
                pred_cy = self._prev_centroid[1] + self._velocity_px_s[1] * min(dt_s, 0.25)
                expected_center = (pred_cx, pred_cy)
                rw, rh = self._appearance.ref_size_px
                half_w = max(55, int(1.35 * rw))
                half_h = max(55, int(1.35 * rh))
                search_roi = (
                    max(0, int(pred_cx - half_w)),
                    max(0, int(pred_cy - half_h)),
                    min(w_w, int(pred_cx + half_w)),
                    min(h_w, int(pred_cy + half_h)),
                )
            else:
                # Full-frame local search when LOST and awaiting re-entry
                search_roi = (0, 0, w_w, h_w)

        # 4. Run fast local segmentation inside search_roi + morphological cleaning
        clean_mask = np.zeros((h_w, w_w), dtype=np.uint8)
        geom = MaskGeometry(None, None, None, None, 0, 0.0, None)
        valid_detection = False

        if self._appearance.is_ready() and search_roi is not None:
            rx0, ry0, rx1, ry1 = search_roi
            if rx1 > rx0 + 4 and ry1 > ry0 + 4:
                raw_roi_mask = self._appearance.segment_roi(work_frame, search_roi)
                raw_full_mask = np.zeros((h_w, w_w), dtype=np.uint8)
                raw_full_mask[ry0:ry1, rx0:rx1] = raw_roi_mask

                rw, rh = self._appearance.ref_size_px
                max_jump = max(75.0, 2.4 * max(rw, rh)) * max(1.0, dt_s * 15.0)
                exp_area = self._appearance.ref_area_px if self._appearance.ref_area_px > 0 else None

                clean_mask = clean_binary_mask(
                    raw_full_mask,
                    expected_center=expected_center,
                    expected_area=exp_area,
                    min_area_px=self.min_area_px,
                    max_center_dist_px=max_jump if expected_center is not None else None,
                )
                geom = extract_mask_geometry(clean_mask)

                # Temporal teleport / area consistency gate
                if geom.area_px >= self.min_area_px and geom.centroid_px is not None:
                    area_ok = True
                    if exp_area is not None and exp_area > 0:
                        ratio = geom.area_px / exp_area
                        area_ok = 0.22 <= ratio <= 3.2
                    jump_ok = True
                    if self._prev_centroid is not None and self._status == "TRACKING":
                        jump = math.hypot(
                            geom.centroid_px[0] - self._prev_centroid[0],
                            geom.centroid_px[1] - self._prev_centroid[1],
                        )
                        jump_ok = jump <= max_jump
                    valid_detection = area_ok and jump_ok
                    if not valid_detection:
                        clean_mask.fill(0)
                        geom = MaskGeometry(None, None, None, None, 0, 0.0, None)

        # 5. State machine: TRACKING <-> REACQUIRING <-> LOST
        displacement_px = 0.0
        if valid_detection and geom.centroid_px is not None:
            cx, cy = geom.centroid_px
            if self._prev_centroid is not None and self._status == "TRACKING":
                displacement_px = round(
                    math.hypot(cx - self._prev_centroid[0], cy - self._prev_centroid[1]),
                    2,
                )
                inst_vx = (cx - self._prev_centroid[0]) / dt_s
                inst_vy = (cy - self._prev_centroid[1]) / dt_s
                self._velocity_px_s = (
                    0.6 * inst_vx + 0.4 * self._velocity_px_s[0],
                    0.6 * inst_vy + 0.4 * self._velocity_px_s[1],
                )
            else:
                self._velocity_px_s = (0.0, 0.0)

            # Update reference area smoothly while tracking
            if self._status == "TRACKING" or self._appearance.ref_area_px <= 0:
                self._appearance.ref_area_px = (
                    0.85 * self._appearance.ref_area_px + 0.15 * geom.area_px
                    if self._appearance.ref_area_px > 0
                    else float(geom.area_px)
                )
            if geom.bbox is not None:
                self._appearance.ref_size_px = (float(geom.bbox[2]), float(geom.bbox[3]))

            self._prev_centroid = (cx, cy)
            self._miss_count = 0
            self._confirm_count += 1

            # Require clean confirmation step when coming back from LOST -> REACQUIRING -> TRACKING
            if self._status in ("LOST", "REACQUIRING") and self._confirm_count < 2 and self._frame_idx > 0:
                self._status = "REACQUIRING"
            else:
                self._status = "TRACKING"
        else:
            self._miss_count += 1
            self._confirm_count = 0
            self._velocity_px_s = (0.0, 0.0)
            if self._miss_count <= self.reacquire_grace_frames and self._frame_idx > 0 and self._status != "LOST":
                self._status = "REACQUIRING"
            else:
                self._status = "LOST"
                self._prev_centroid = None
            self.grounder.request_grounding(work_frame, timestamp_ms, description, force=True)

        proc_ms = max(0.05, (time.perf_counter() - t0) * 1000.0)
        fps_instant = round(1000.0 / proc_ms, 2)
        speed_px_s = round(math.hypot(self._velocity_px_s[0], self._velocity_px_s[1]), 2)

        record = {
            "frame_idx": self._frame_idx,
            "timestamp_ms": round(float(timestamp_ms), 2),
            "status": self._status,
            "centroid_px": geom.centroid_px,
            "centroid_norm": geom.centroid_norm,
            "bbox": geom.bbox,
            "orientation_deg": geom.orientation_deg,
            "area_px": geom.area_px,
            "area_pct": geom.area_pct,
            "displacement_px": displacement_px,
            "velocity_px_s": speed_px_s,
            "fps_instant": fps_instant,
            "vlm_sync_age_ms": vlm_sync_age_ms,
        }

        self._prev_timestamp_ms = float(timestamp_ms)
        self._frame_idx += 1

        return {
            **record,
            "mask": clean_mask,
            "contour": geom.contour,
            "work_frame": work_frame,
            "proc_ms": round(proc_ms, 3),
        }
