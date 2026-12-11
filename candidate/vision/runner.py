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


def _has_cv2_gui() -> bool:
    info = cv2.getBuildInformation()
    return any(tok in info for tok in ("Win32 UI:                    YES", "GTK+:                        YES", "QT:                          YES"))


class _LivePreviewWindow:
    """Live preview window using OpenCV HighGUI if available, else built-in tkinter."""

    def __init__(
        self,
        initial_prompt: str = "",
        title: str = "Level 3 — Live Camera Preview (Press Q or Esc to stop)",
    ) -> None:
        self.title = title
        self.current_prompt = initial_prompt
        self.reset_requested = False
        self._closed = False
        self._use_cv2 = _has_cv2_gui()
        self._tk_root: Any = None
        self._tk_label: Any = None
        self._tk_photo: Any = None
        self._tk_entry: Any = None

        if not self._use_cv2:
            import tkinter as tk

            self._tk = tk
            root = tk.Tk()
            root.title(self.title)
            root.configure(bg="#121218")
            label = tk.Label(root, bg="#121218")
            label.pack(padx=6, pady=(6, 4))

            bar = tk.Frame(root, bg="#1b1c24")
            bar.pack(fill="x", padx=6, pady=(0, 6))

            tk.Label(
                bar,
                text="Prompt:",
                fg="#d8dce8",
                bg="#1b1c24",
                font=("Segoe UI", 9, "bold"),
            ).pack(side="left", padx=(6, 4), pady=6)

            prompt_var = tk.StringVar(value=initial_prompt)
            entry = tk.Entry(
                bar,
                textvariable=prompt_var,
                width=32,
                bg="#262834",
                fg="#ffffff",
                insertbackground="#ffffff",
                relief="flat",
                font=("Segoe UI", 10),
            )
            entry.pack(side="left", padx=4, pady=6)

            def _apply_prompt(_event: Any = None) -> None:
                val = prompt_var.get().strip()
                if val:
                    self.current_prompt = val
                    self.reset_requested = True
                root.focus_set()

            def _reset_track(_event: Any = None) -> None:
                self.reset_requested = True

            def _on_close(_event: Any = None) -> None:
                self._closed = True

            tk.Button(
                bar,
                text="Apply",
                command=_apply_prompt,
                bg="#2b6cb0",
                fg="#ffffff",
                relief="flat",
                padx=10,
                font=("Segoe UI", 9, "bold"),
            ).pack(side="left", padx=4, pady=6)

            tk.Button(
                bar,
                text="Re-acquire (R)",
                command=_reset_track,
                bg="#2f855a",
                fg="#ffffff",
                relief="flat",
                padx=10,
                font=("Segoe UI", 9, "bold"),
            ).pack(side="left", padx=4, pady=6)

            tk.Button(
                bar,
                text="Quit (Q)",
                command=_on_close,
                bg="#c53030",
                fg="#ffffff",
                relief="flat",
                padx=10,
                font=("Segoe UI", 9, "bold"),
            ).pack(side="right", padx=6, pady=6)

            def _on_key(event: Any) -> None:
                if root.focus_get() == entry:
                    return
                if event.keysym in ("q", "Q", "Escape"):
                    _on_close()
                elif event.keysym in ("r", "R"):
                    _reset_track()

            entry.bind("<Return>", _apply_prompt)
            root.protocol("WM_DELETE_WINDOW", _on_close)
            root.bind("<Escape>", _on_close)
            root.bind("<KeyPress>", _on_key)
            self._tk_root = root
            self._tk_label = label
            self._tk_entry = entry

    def show(self, frame_bgr: np.ndarray) -> bool:
        if self._closed:
            return False
        if self._use_cv2:
            cv2.imshow(self.title, frame_bgr)
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), 27):
                self._closed = True
                return False
            return True

        rgb = np.ascontiguousarray(cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB))
        h, w = rgb.shape[:2]
        ppm = f"P6\n{w} {h}\n255\n".encode("ascii") + rgb.tobytes()
        photo = self._tk.PhotoImage(data=ppm, format="PPM")
        self._tk_photo = photo
        self._tk_label.configure(image=photo)
        try:
            self._tk_root.update_idletasks()
            self._tk_root.update()
        except self._tk.TclError:
            self._closed = True
            return False
        return not self._closed

    def close(self) -> None:
        self._closed = True
        if self._use_cv2:
            try:
                cv2.destroyWindow(self.title)
            except cv2.error:
                pass
        elif self._tk_root is not None:
            try:
                self._tk_root.destroy()
            except Exception:
                pass
            self._tk_root = None


def run_pipeline(
    prompt: str,
    video_path: Optional[str] = None,
    live_source: Optional[str] = None,
    out_dir: str = "candidate/vision/out",
    mode: str = "auto",
    fps: float = 30.0,
    max_frames: Optional[int] = None,
    write_video: bool = True,
    preview: bool = False,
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
    preview_win = _LivePreviewWindow(initial_prompt=prompt) if preview else None
    latencies_ms: List[float] = []
    status_counts: Dict[str, int] = {}

    try:
        with tracks_path.open("w", encoding="utf-8") as jsonl_file:
            for frame_bgr, ts_ms in frame_iter:
                active_prompt = preview_win.current_prompt if preview_win is not None else prompt
                if preview_win is not None and preview_win.reset_requested:
                    pipeline.tracker.reset()
                    preview_win.reset_requested = False

                res = pipeline.process_frame(frame_bgr, ts_ms, active_prompt)
                latencies_ms.append(float(res["proc_ms"]))
                status_counts[res["status"]] = status_counts.get(res["status"], 0) + 1

                record = {k: res[k] for k in TRACK_SCHEMA_KEYS}
                jsonl_file.write(json.dumps(record) + "\n")

                if write_video or preview_win is not None:
                    vis = render_annotated_frame(res, active_prompt)
                    if write_video:
                        if writer is None:
                            vh, vw = vis.shape[:2]
                            fourcc = cv2.VideoWriter_fourcc(*"mp4v")
                            writer = cv2.VideoWriter(str(video_write_path), fourcc, source_fps, (vw, vh))
                        writer.write(vis)
                    if preview_win is not None and not preview_win.show(vis):
                        break
    finally:
        if writer is not None:
            writer.release()
        if preview_win is not None:
            preview_win.close()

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
    parser.add_argument("--preview", "--show", action="store_true", help="Display live annotated preview window (press Q or Esc to stop)")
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
        preview=args.preview,
    )
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
