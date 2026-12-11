"""Pluggable asynchronous plain-English Vision-Language Grounder.

Supports:
  1. Live OpenAI-compatible or Gemini REST VLM endpoints via environment variables:
       VISION_API_URL, VISION_API_KEY, VISION_MODEL
  2. Offline / mock grounding mode for deterministic local testing and CPU FPS
     benchmarking without paid API keys (or pasted JSON override via
     MOCK_GROUNDING_JSON).

All network or simulated VLM inference executes in a background worker thread so
the per-frame segmentation/tracking loop is never blocked.
"""

from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests

try:
    from dotenv import load_dotenv
except ImportError:  # pragma: no cover
    load_dotenv = None


SYSTEM_GROUNDING_PROMPT = (
    "You are a precision visual object grounder for robotics video tracking. "
    "Given an image and a plain-English target description, determine whether the "
    "described object is currently visible and return STRICT JSON ONLY with keys:\n"
    '  "present": boolean,\n'
    '  "bbox_norm": [x, y, w, h] in [0.0, 1.0] (top-left x, y and width, height; null if not present),\n'
    '  "confidence": float in [0.0, 1.0],\n'
    '  "color_hint": short lowercase color word or null\n'
    "Do not hallucinate an object if it is occluded or absent."
)


@dataclass
class GroundingResult:
    """Normalized grounding prediction returned by VisionGrounder."""

    present: bool
    bbox_norm: Optional[List[float]]
    confidence: float
    timestamp_ms: float
    received_wall_s: float
    source: str
    color_hint: Optional[str] = None
    raw_response: Optional[Dict[str, Any]] = field(default=None, repr=False)
    source_frame: Optional[np.ndarray] = field(default=None, repr=False)


def _load_env_files() -> None:
    """Load .env files from candidate/vision/.env or repository root if present."""
    here = Path(__file__).resolve().parent
    candidates = [here / ".env", here.parent.parent / ".env"]
    for env_path in candidates:
        if env_path.is_file():
            if load_dotenv is not None:
                load_dotenv(env_path, override=False)
            else:
                for line in env_path.read_text(encoding="utf-8").splitlines():
                    stripped = line.strip()
                    if not stripped or stripped.startswith("#") or "=" not in stripped:
                        continue
                    k, v = stripped.split("=", 1)
                    os.environ.setdefault(k.strip(), v.strip().strip('"').strip("'"))


def _extract_json_block(text: str) -> Dict[str, Any]:
    """Parse JSON from raw text, stripping optional Markdown code fences."""
    cleaned = text.strip()
    fence_match = re.search(r"```(?:json)?\s*([\s\S]*?)```", cleaned, re.IGNORECASE)
    if fence_match:
        cleaned = fence_match.group(1).strip()
    else:
        brace_match = re.search(r"\{[\s\S]*\}", cleaned)
        if brace_match:
            cleaned = brace_match.group(0)
    return json.loads(cleaned)


def _normalize_bbox_norm(raw_box: Any) -> Optional[List[float]]:
    """Normalize [x, y, w, h] in [0, 1] or [0, 1000] into clamped [0, 1]."""
    if not isinstance(raw_box, (list, tuple)) or len(raw_box) != 4:
        return None
    vals = [float(v) for v in raw_box]
    if max(vals) > 1.5:
        vals = [v / 1000.0 for v in vals]
    x, y, w, h = vals
    x = max(0.0, min(1.0, x))
    y = max(0.0, min(1.0, y))
    w = max(0.0, min(1.0 - x, w))
    h = max(0.0, min(1.0 - y, h))
    if w <= 1e-4 or h <= 1e-4:
        return None
    return [round(x, 5), round(y, 5), round(w, 5), round(h, 5)]


def _parse_prompt_cues(prompt: str) -> Tuple[Optional[str], Optional[str]]:
    """Extract simple color and spatial cues from a plain-English description."""
    lower = prompt.lower()
    color_aliases = {
        "crimson": "red",
        "scarlet": "red",
        "red": "red",
        "blue": "blue",
        "navy": "blue",
        "azure": "blue",
        "green": "green",
        "lime": "green",
        "emerald": "green",
        "yellow": "yellow",
        "gold": "yellow",
        "orange": "orange",
        "amber": "orange",
        "cyan": "cyan",
        "teal": "cyan",
        "purple": "purple",
        "violet": "purple",
        "magenta": "purple",
        "silver": "silver",
        "gray": "silver",
        "grey": "silver",
        "metallic": "silver",
        "white": "white",
        "black": "black",
        "dark": "black",
    }
    color_hint = None
    for token, norm_color in color_aliases.items():
        if re.search(rf"\b{re.escape(token)}\b", lower):
            color_hint = norm_color
            break

    if color_hint is None:
        for token in ("person", "face", "human", "head", "speaker", "candidate", "me", "self"):
            if re.search(rf"\b{re.escape(token)}\b", lower):
                color_hint = "person"
                break

    spatial_hint = None
    for region in ("left", "right", "top", "upper", "bottom", "lower", "center", "middle"):
        if re.search(rf"\b{region}\b", lower):
            spatial_hint = region
            break
    return color_hint, spatial_hint


def _color_likelihood_mask(frame_bgr: np.ndarray, color_hint: Optional[str]) -> np.ndarray:
    """Compute a binary foreground candidate mask for offline/mock grounding."""
    hsv = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2HSV)
    h, s, v = cv2.split(hsv)

    if color_hint == "red":
        m1 = cv2.inRange(hsv, np.array([0, 75, 45]), np.array([12, 255, 255]))
        m2 = cv2.inRange(hsv, np.array([165, 75, 45]), np.array([180, 255, 255]))
        return cv2.bitwise_or(m1, m2)
    if color_hint == "orange":
        return cv2.inRange(hsv, np.array([10, 90, 60]), np.array([24, 255, 255]))
    if color_hint == "yellow":
        return cv2.inRange(hsv, np.array([22, 80, 60]), np.array([36, 255, 255]))
    if color_hint == "green":
        return cv2.inRange(hsv, np.array([38, 60, 45]), np.array([85, 255, 255]))
    if color_hint == "cyan":
        return cv2.inRange(hsv, np.array([82, 60, 45]), np.array([102, 255, 255]))
    if color_hint == "blue":
        return cv2.inRange(hsv, np.array([100, 70, 45]), np.array([132, 255, 255]))
    if color_hint == "purple":
        return cv2.inRange(hsv, np.array([130, 60, 45]), np.array([162, 255, 255]))
    if color_hint == "white":
        return cv2.inRange(hsv, np.array([0, 0, 195]), np.array([180, 48, 255]))
    if color_hint == "black":
        return cv2.inRange(hsv, np.array([0, 0, 0]), np.array([180, 90, 55]))
    if color_hint == "silver":
        # Low saturation mid-brightness metallic foreground vs local background contrast
        low_sat = (s < 55) & (v > 95) & (v < 230)
        lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB)
        med_l = float(np.median(lab[:, :, 0]))
        diff_l = np.abs(lab[:, :, 0].astype(np.float32) - med_l) > 18.0
        return ((low_sat & diff_l).astype(np.uint8)) * 255

    if color_hint == "person":
        # YCrCb skin-tone cue for reliable offline person/face grounding on live webcams
        ycrcb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2YCrCb)
        return cv2.inRange(ycrcb, np.array([55, 133, 77]), np.array([255, 173, 127]))

    # Generic saliency fallback: Lab distance from frame-border background median
    lab = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    h_img, w_img = lab.shape[:2]
    b = max(8, min(h_img, w_img) // 16)
    border = np.concatenate(
        [
            lab[:b, :, :].reshape(-1, 3),
            lab[:, :b, :].reshape(-1, 3),
            lab[:, -b:, :].reshape(-1, 3),
        ],
        axis=0,
    )
    med = np.median(border, axis=0)
    dist = np.linalg.norm(lab - med, axis=2)
    return ((dist > 30.0).astype(np.uint8)) * 255


class VisionGrounder:
    """Asynchronous plain-English grounding adapter for live API or offline/mock mode."""

    def __init__(
        self,
        mode: str = "auto",
        api_url: Optional[str] = None,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        min_interval_ms: float = 500.0,
        timeout_s: float = 8.0,
        mock_latency_ms: float = 20.0,
        mock_json: Optional[str] = None,
    ) -> None:
        _load_env_files()
        self.api_url = (api_url or os.environ.get("VISION_API_URL", "")).strip()
        self.api_key = (api_key or os.environ.get("VISION_API_KEY", "")).strip()
        self.model = (model or os.environ.get("VISION_MODEL", "gpt-4o-mini")).strip()
        env_mode = os.environ.get("VISION_GROUNDER_MODE", "auto").strip().lower()
        chosen_mode = (mode if mode != "auto" else env_mode).lower()

        if chosen_mode == "auto":
            self.mode = "api" if (self.api_url and self.api_key) else "mock"
        else:
            self.mode = chosen_mode

        self.min_interval_ms = float(min_interval_ms)
        self.timeout_s = float(timeout_s)
        self.mock_latency_ms = float(mock_latency_ms)
        self.mock_json = mock_json or os.environ.get("MOCK_GROUNDING_JSON")

        self._lock = threading.Lock()
        self._in_flight = False
        self._last_request_wall_s = 0.0
        self._latest_result: Optional[GroundingResult] = None
        self._latest_seq = 0
        self._consumed_seq = 0

    def request_grounding(
        self,
        frame_bgr: np.ndarray,
        timestamp_ms: float,
        prompt: str,
        force: bool = False,
    ) -> bool:
        """Submit a non-blocking grounding job if no worker is active and cooldown elapsed."""
        now_s = time.perf_counter()
        with self._lock:
            if self._in_flight:
                return False
            if not force and (now_s - self._last_request_wall_s) * 1000.0 < self.min_interval_ms:
                return False
            self._in_flight = True
            self._last_request_wall_s = now_s

        # Copy compact resized frame for thread safety without blocking caller
        frame_copy = self._prepare_grounder_frame(frame_bgr)
        worker = threading.Thread(
            target=self._run_worker,
            args=(frame_copy, float(timestamp_ms), str(prompt)),
            daemon=True,
        )
        worker.start()
        return True

    def poll_latest(self) -> Tuple[Optional[GroundingResult], float, bool]:
        """Return (latest_result, vlm_sync_age_ms, is_fresh_unread) immediately."""
        now_s = time.perf_counter()
        with self._lock:
            res = self._latest_result
            if res is None:
                return None, -1.0, False
            age_ms = round((now_s - res.received_wall_s) * 1000.0, 2)
            is_fresh = self._latest_seq > self._consumed_seq
            if is_fresh:
                self._consumed_seq = self._latest_seq
            return res, age_ms, is_fresh

    def wait_for_pending(self, timeout_s: float = 2.0) -> None:
        """Optional helper for unit tests or initial frame warmup."""
        deadline = time.perf_counter() + timeout_s
        while time.perf_counter() < deadline:
            with self._lock:
                if not self._in_flight:
                    return
            time.sleep(0.005)

    @staticmethod
    def _prepare_grounder_frame(frame_bgr: np.ndarray, max_dim: int = 512) -> np.ndarray:
        h, w = frame_bgr.shape[:2]
        scale = min(1.0, float(max_dim) / max(h, w))
        if scale < 1.0:
            return cv2.resize(frame_bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
        return frame_bgr.copy()

    def _run_worker(self, frame_bgr: np.ndarray, timestamp_ms: float, prompt: str) -> None:
        try:
            if self.mode == "api" and self.api_url:
                result = self._call_live_api(frame_bgr, timestamp_ms, prompt)
            else:
                result = self._run_mock_grounder(frame_bgr, timestamp_ms, prompt)
        except Exception as exc:  # noqa: BLE001
            result = GroundingResult(
                present=False,
                bbox_norm=None,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                received_wall_s=time.perf_counter(),
                source=f"{self.mode}:error",
                raw_response={"error": str(exc)},
            )

        with self._lock:
            result.source_frame = frame_bgr
            self._latest_result = result
            self._latest_seq += 1
            self._in_flight = False

    def _call_live_api(self, frame_bgr: np.ndarray, timestamp_ms: float, prompt: str) -> GroundingResult:
        ok, buf = cv2.imencode(".jpg", frame_bgr, [int(cv2.IMWRITE_JPEG_QUALITY), 85])
        if not ok:
            raise RuntimeError("Failed to JPEG-encode frame for VLM request.")
        b64 = base64.b64encode(buf.tobytes()).decode("ascii")
        user_text = f'Target description: "{prompt}". Return strict JSON only.'

        is_gemini = "generativelanguage.googleapis.com" in self.api_url or ":generateContent" in self.api_url
        if is_gemini:
            url = self.api_url
            if "{model}" in url:
                url = url.replace("{model}", self.model)
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["x-goog-api-key"] = self.api_key
            payload = {
                "contents": [
                    {
                        "parts": [
                            {"text": f"{SYSTEM_GROUNDING_PROMPT}\n\n{user_text}"},
                            {"inline_data": {"mime_type": "image/jpeg", "data": b64}},
                        ]
                    }
                ],
                "generationConfig": {"responseMimeType": "application/json", "temperature": 0.0},
            }
            resp = requests.post(url, headers=headers, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
            text = data["candidates"][0]["content"]["parts"][0]["text"]
        else:
            headers = {"Content-Type": "application/json"}
            if self.api_key:
                headers["Authorization"] = f"Bearer {self.api_key}"
            payload = {
                "model": self.model,
                "temperature": 0.0,
                "response_format": {"type": "json_object"},
                "messages": [
                    {"role": "system", "content": SYSTEM_GROUNDING_PROMPT},
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": user_text},
                            {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                        ],
                    },
                ],
            }
            resp = requests.post(self.api_url, headers=headers, json=payload, timeout=self.timeout_s)
            resp.raise_for_status()
            data = resp.json()
            text = data["choices"][0]["message"]["content"]

        parsed = _extract_json_block(text)
        present = bool(parsed.get("present", False))
        bbox_norm = _normalize_bbox_norm(parsed.get("bbox_norm")) if present else None
        if bbox_norm is None:
            present = False
        return GroundingResult(
            present=present,
            bbox_norm=bbox_norm,
            confidence=float(parsed.get("confidence", 0.9 if present else 0.0)),
            timestamp_ms=timestamp_ms,
            received_wall_s=time.perf_counter(),
            source=f"api:{self.model}",
            color_hint=parsed.get("color_hint"),
            raw_response=parsed,
        )

    def _run_mock_grounder(self, frame_bgr: np.ndarray, timestamp_ms: float, prompt: str) -> GroundingResult:
        if self.mock_latency_ms > 0:
            time.sleep(self.mock_latency_ms / 1000.0)

        if self.mock_json:
            parsed = _extract_json_block(self.mock_json)
            present = bool(parsed.get("present", False))
            bbox_norm = _normalize_bbox_norm(parsed.get("bbox_norm")) if present else None
            return GroundingResult(
                present=present and bbox_norm is not None,
                bbox_norm=bbox_norm,
                confidence=float(parsed.get("confidence", 0.95 if present else 0.0)),
                timestamp_ms=timestamp_ms,
                received_wall_s=time.perf_counter(),
                source="mock:json",
                color_hint=parsed.get("color_hint"),
                raw_response=parsed,
            )

        color_hint, spatial_hint = _parse_prompt_cues(prompt)
        raw_mask = _color_likelihood_mask(frame_bgr, color_hint)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
        cleaned = cv2.morphologyEx(raw_mask, cv2.MORPH_OPEN, kernel)
        cleaned = cv2.morphologyEx(cleaned, cv2.MORPH_CLOSE, kernel)

        num_labels, _, stats, centroids = cv2.connectedComponentsWithStats(cleaned, connectivity=8)
        h, w = frame_bgr.shape[:2]
        min_area = max(300, int(0.0012 * w * h))
        max_area = int(0.60 * w * h)

        best_idx = -1
        best_score = -1.0
        for idx in range(1, num_labels):
            area = int(stats[idx, cv2.CC_STAT_AREA])
            if area < min_area or area > max_area:
                continue
            cx_norm = float(centroids[idx][0]) / w
            cy_norm = float(centroids[idx][1]) / h
            spatial_weight = 1.0
            if spatial_hint == "left":
                spatial_weight = max(0.1, 1.3 - cx_norm)
            elif spatial_hint == "right":
                spatial_weight = max(0.1, 0.3 + cx_norm)
            elif spatial_hint in ("top", "upper"):
                spatial_weight = max(0.1, 1.3 - cy_norm)
            elif spatial_hint in ("bottom", "lower"):
                spatial_weight = max(0.1, 0.3 + cy_norm)
            elif spatial_hint in ("center", "middle"):
                spatial_weight = max(0.1, 1.2 - np.hypot(cx_norm - 0.5, cy_norm - 0.5))

            score = area * spatial_weight
            if score > best_score:
                best_score = score
                best_idx = idx

        if best_idx == -1:
            return GroundingResult(
                present=False,
                bbox_norm=None,
                confidence=0.0,
                timestamp_ms=timestamp_ms,
                received_wall_s=time.perf_counter(),
                source="mock:visual",
                color_hint=color_hint,
            )

        bx = int(stats[best_idx, cv2.CC_STAT_LEFT])
        by = int(stats[best_idx, cv2.CC_STAT_TOP])
        bw = int(stats[best_idx, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_idx, cv2.CC_STAT_HEIGHT])
        bbox_norm = _normalize_bbox_norm([bx / w, by / h, bw / w, bh / h])
        return GroundingResult(
            present=bbox_norm is not None,
            bbox_norm=bbox_norm,
            confidence=0.92,
            timestamp_ms=timestamp_ms,
            received_wall_s=time.perf_counter(),
            source="mock:visual",
            color_hint=color_hint,
        )
