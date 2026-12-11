"""Runner & Core API for Level 3 Live Prompt-Driven Object Segmentation & Localization.

Exposes:
  - `VisionPipeline.process_frame(frame, timestamp, description) -> result`
  - Top-level `process_frame(frame, timestamp, description) -> result`
  - CLI supporting `--prompt "<description>"` with `--video <path>` or `--live <camera|frame_dir|stream>`
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

import cv2
import numpy as np

if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))
    from candidate.vision.grounder import VisionGrounder
    from candidate.vision.segmenter_tracker import SegmenterTracker
else:
    from .grounder import VisionGrounder
    from .segmenter_tracker import SegmenterTracker


TRACK_SCHEMA_KEYS = (
    "frame_idx",
    "timestamp_ms",
    "status",
    "centroid_px",
    "centroid_norm",
    "bbox",
    "orientation_deg",
    "area_px",
    "area_pct",
    "displacement_px",
    "velocity_px_s",
    "fps_instant",
    "vlm_sync_age_ms",
)


class VisionPipeline:
    """Stateful dual-mode segmentation & localization pipeline."""

    def __init__(
        self,
        mode: str = "auto",
        working_width: int = 640,
        keyframe_interval_ms: float = 1200.0,
        mock_latency_ms: float = 20.0,
        wait_initial_grounding: bool = True,
    ) -> None:
        self.grounder = VisionGrounder(mode=mode, mock_latency_ms=mock_latency_ms)
        self.tracker = SegmenterTracker(
            grounder=self.grounder,
            working_width=working_width,
            keyframe_interval_ms=keyframe_interval_ms,
        )
        self.wait_initial_grounding = wait_initial_grounding
        self._last_prompt: Optional[str] = None

    def process_frame(
        self,
        frame: np.ndarray,
        timestamp: float,
        description: str,
    ) -> Dict[str, Any]:
        """Process a single BGR image frame at `timestamp` (ms) for `description`."""
        if self._last_prompt is not None and description != self._last_prompt:
            self.tracker.reset()
        self._last_prompt = description
        return self.tracker.process_frame(
            frame_bgr=frame,
            timestamp_ms=float(timestamp),
            description=description,
            wait_initial_grounding=self.wait_initial_grounding,
        )


_DEFAULT_PIPELINE: Optional[VisionPipeline] = None


def process_frame(
    frame: np.ndarray,
    timestamp: float,
    description: str,
) -> Dict[str, Any]:
    """Top-level functional API: `process_frame(frame, timestamp, description) -> result`."""
    global _DEFAULT_PIPELINE
    if _DEFAULT_PIPELINE is None:
        _DEFAULT_PIPELINE = VisionPipeline()
    return _DEFAULT_PIPELINE.process_frame(frame, timestamp, description)


def render_annotated_frame(result: Dict[str, Any], prompt: str) -> np.ndarray:
    """Draw semi-transparent mask, contour, centroid crosshair, orientation arrow, and HUD."""
    frame = result["work_frame"].copy()
    mask = result["mask"]
    status = result["status"]

    status_colors = {
        "TRACKING": (40, 210, 60),
        "REACQUIRING": (0, 190, 255),
        "LOST": (45, 45, 235),
    }
    color = status_colors.get(status, (200, 200, 200))

    if mask is not None and result["area_px"] > 0:
        overlay = frame.copy()
        overlay[mask > 0] = (40, 220, 120)
        cv2.addWeighted(overlay, 0.38, frame, 0.62, 0.0, dst=frame)

    if result.get("contour") is not None:
        cv2.drawContours(frame, [result["contour"]], -1, (0, 255, 180), 2)

    if result["bbox"] is not None:
        bx, by, bw, bh = result["bbox"]
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), color, 2)

    if result["centroid_px"] is not None:
        cx, cy = int(round(result["centroid_px"][0])), int(round(result["centroid_px"][1]))
        cv2.line(frame, (cx - 12, cy), (cx + 12, cy), (255, 255, 255), 2)
        cv2.line(frame, (cx, cy - 12), (cx, cy + 12), (255, 255, 255), 2)
        cv2.circle(frame, (cx, cy), 4, color, -1)

        if result["orientation_deg"] is not None:
            rad = math.radians(result["orientation_deg"])
            arrow_len = 42.0
            ax = int(round(cx + arrow_len * math.cos(rad)))
            ay = int(round(cy + arrow_len * math.sin(rad)))
            cv2.arrowedLine(frame, (cx, cy), (ax, ay), (255, 215, 0), 2, tipLength=0.25)

    # Top HUD bar
    cv2.rectangle(frame, (0, 0), (frame.shape[1], 56), (18, 18, 24), -1)
    cv2.rectangle(frame, (10, 10), (160, 44), color, -1)
    cv2.putText(frame, status, (18, 33), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (15, 15, 15), 2, cv2.LINE_AA)

    age_str = f"{result['vlm_sync_age_ms']:.0f}ms" if result["vlm_sync_age_ms"] >= 0 else "pending"
    hud_line1 = f"FPS: {result['fps_instant']:.1f} | Area: {result['area_px']}px ({result['area_pct']:.2f}%) | VLM age: {age_str}"
    hud_line2 = f"Prompt: {prompt[:64]}"
    cv2.putText(frame, hud_line1, (172, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (235, 235, 240), 1, cv2.LINE_AA)
    cv2.putText(frame, hud_line2, (172, 46), cv2.FONT_HERSHEY_SIMPLEX, 0.46, (180, 210, 255), 1, cv2.LINE_AA)

    return frame


def _iter_video_frames(video_path: Path, max_frames: Optional[int]) -> Tuple[Iterable[Tuple[np.ndarray, float]], float]:
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise FileNotFoundError(f"Could not open video file: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or math.isnan(fps):
        fps = 30.0

    def _gen() -> Iterable[Tuple[np.ndarray, float]]:
        idx = 0
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                ts_ms = cap.get(cv2.CAP_PROP_POS_MSEC)
                if ts_ms <= 0 and idx > 0:
                    ts_ms = idx * (1000.0 / fps)
                yield frame, ts_ms
                idx += 1
        finally:
            cap.release()

    return _gen(), float(fps)


def _iter_live_frames(
    source: str,
    fallback_fps: float,
    max_frames: Optional[int],
    poll_timeout_s: float = 1.5,
) -> Tuple[Iterable[Tuple[np.ndarray, float]], float]:
    src_path = Path(source)
    if src_path.is_dir():
        exts = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}

        def _dir_gen() -> Iterable[Tuple[np.ndarray, float]]:
            seen = set()
            idx = 0
            last_new_wall = time.perf_counter()
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                files = sorted(p for p in src_path.iterdir() if p.is_file() and p.suffix.lower() in exts)
                new_files = [f for f in files if f.name not in seen]
                if not new_files:
                    if time.perf_counter() - last_new_wall >= poll_timeout_s:
                        break
                    time.sleep(0.02)
                    continue
                for f in new_files:
                    if max_frames is not None and idx >= max_frames:
                        break
                    img = cv2.imread(str(f))
                    seen.add(f.name)
                    if img is None:
                        continue
                    last_new_wall = time.perf_counter()
                    yield img, idx * (1000.0 / fallback_fps)
                    idx += 1

        return _dir_gen(), fallback_fps

    cam_or_url: Any = int(source) if source.isdigit() else source
    cap = cv2.VideoCapture(cam_or_url)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open live stream/camera source: {source}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps <= 0 or math.isnan(fps):
        fps = fallback_fps

    def _stream_gen() -> Iterable[Tuple[np.ndarray, float]]:
        idx = 0
        t0 = time.perf_counter()
        try:
            while True:
                if max_frames is not None and idx >= max_frames:
                    break
                ok, frame = cap.read()
                if not ok:
                    break
                yield frame, (time.perf_counter() - t0) * 1000.0
                idx += 1
        finally:
            cap.release()

    return _stream_gen(), float(fps)


def run_pipeline(
    prompt: str,
    video_path: Optional[str] = None,
    live_source: Optional[str] = None,
    out_dir: str = "candidate/vision/out",
    mode: str = "auto",
    fps: float = 30.0,
    max_frames: Optional[int] = None,
    write_video: bool = True,
    mock_latency_ms: float = 20.0,
) -> Dict[str, Any]:
    """Run the Level 3 vision pipeline end-to-end on a video file or live stream."""
    if not video_path and not live_source:
        raise ValueError("Provide either --video <path> or --live <camera|frame_dir|stream>.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    tracks_path = out_path / "tracks.jsonl"
    annotated_path = out_path / "annotated.mp4"
    same_video_target = bool(
        write_video and video_path and Path(video_path).resolve() == annotated_path.resolve()
    )
    video_write_path = (out_path / ".annotated_tmp.mp4") if same_video_target else annotated_path

    if video_path:
        frame_iter, source_fps = _iter_video_frames(Path(video_path), max_frames)
    else:
        frame_iter, source_fps = _iter_live_frames(str(live_source), fps, max_frames)

    pipeline = VisionPipeline(mode=mode, mock_latency_ms=mock_latency_ms)
    writer: Optional[cv2.VideoWriter] = None
    latencies_ms: List[float] = []
    status_counts: Dict[str, int] = {}

    with tracks_path.open("w", encoding="utf-8") as jsonl_file:
        for frame_bgr, ts_ms in frame_iter:
            res = pipeline.process_frame(frame_bgr, ts_ms, prompt)
            latencies_ms.append(float(res["proc_ms"]))
            status_counts[res["status"]] = status_counts.get(res["status"], 0) + 1

            record = {k: res[k] for k in TRACK_SCHEMA_KEYS}
            jsonl_file.write(json.dumps(record) + "\n")

            if write_video:
                vis = render_annotated_frame(res, prompt)
                if writer is None:
                    vh, vw = vis.shape[:2]
                    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                    writer = cv2.VideoWriter(str(video_write_path), fourcc, source_fps, (vw, vh))
                writer.write(vis)

    if writer is not None:
        writer.release()
    if same_video_target and video_write_path.exists():
        os.replace(video_write_path, annotated_path)

    avg_ms = float(np.mean(latencies_ms)) if latencies_ms else 0.0
    p95_ms = float(np.percentile(latencies_ms, 95)) if latencies_ms else 0.0
    sustained_fps = (1000.0 / avg_ms) if avg_ms > 0 else 0.0

    return {
        "frames_processed": len(latencies_ms),
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "sustained_fps": round(sustained_fps, 2),
        "status_counts": status_counts,
        "tracks_path": str(tracks_path),
        "annotated_path": str(annotated_path) if write_video else None,
        "grounder_mode": pipeline.grounder.mode,
    }


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Level 3 Live Prompt-Driven Object Segmentation & Localization")
    parser.add_argument("--prompt", required=True, help="Plain-English target object description")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--video", help="Path to a complete video file (.mp4/.avi)")
    group.add_argument("--live", help="Live source: camera index (e.g. 0), frame directory, or stream URL")
    parser.add_argument("--out-dir", default="candidate/vision/out", help="Output directory for tracks.jsonl & annotated.mp4")
    parser.add_argument("--mode", choices=("auto", "api", "mock"), default="auto", help="Grounding backend mode")
    parser.add_argument("--fps", type=float, default=30.0, help="Fallback FPS for directory/stream inputs")
    parser.add_argument("--max-frames", type=int, default=None, help="Optional maximum frames to process")
    parser.add_argument("--no-video-out", action="store_true", help="Skip writing annotated.mp4")
    args = parser.parse_args(argv)

    summary = run_pipeline(
        prompt=args.prompt,
        video_path=args.video,
        live_source=args.live,
        out_dir=args.out_dir,
        mode=args.mode,
        fps=args.fps,
        max_frames=args.max_frames,
        write_video=not args.no_video_out,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
