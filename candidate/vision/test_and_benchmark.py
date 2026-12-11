"""Verification suite and CPU FPS benchmark for the Level 3 vision pipeline.

Verifies:
  1. Synthetic rotated-shape mask cleaning & geometry extraction (centroid, area, orientation).
  2. End-to-end sample video processing with absence/occlusion (LOST -> REACQUIRING -> TRACKING),
     generating `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`.
  3. Live frame-directory streaming (`--live <dir>`) and top-level `process_frame` API.
  4. Teleport/noise-spike rejection without hallucinating a mask.
  5. Sustained CPU sampling-rate benchmark (`>= 15 FPS`, average and p95 latency in ms).
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from candidate.vision.grounder import VisionGrounder
from candidate.vision.runner import TRACK_SCHEMA_KEYS, VisionPipeline, process_frame
from candidate.vision.segmenter_tracker import clean_binary_mask, extract_mask_geometry


def _draw_rotated_rect_mask(
    h: int,
    w: int,
    center: Tuple[float, float],
    size: Tuple[float, float],
    angle_deg: float,
) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    box = cv2.boxPoints(((center[0], center[1]), (size[0], size[1]), angle_deg))
    cv2.fillConvexPoly(mask, np.int32(np.round(box)), 255)
    return mask


def test_synthetic_rotated_mask_geometry() -> Dict[str, float]:
    """Verify morphological cleaning + centroid, area, and principal-axis angle on rotated shapes."""
    h, w = 480, 640
    cases = [
        ((210.0, 180.0), (130.0, 38.0), 0.0),
        ((320.0, 240.0), (130.0, 38.0), 28.5),
        ((410.0, 310.0), (130.0, 38.0), -45.0),
        ((275.0, 260.0), (130.0, 38.0), 65.0),
    ]
    rng = np.random.default_rng(42)
    max_centroid_err = 0.0
    max_angle_err = 0.0
    max_area_err_pct = 0.0

    for center, size, angle_deg in cases:
        gt_mask = _draw_rotated_rect_mask(h, w, center, size, angle_deg)
        noisy = gt_mask.copy()

        # Add salt noise specks and a small interior hole to verify morphological open/close
        for _ in range(40):
            nx = int(rng.integers(5, w - 5))
            ny = int(rng.integers(5, h - 5))
            if gt_mask[ny, nx] == 0:
                noisy[ny : ny + 2, nx : nx + 2] = 255
        cv2.circle(noisy, (int(center[0]), int(center[1])), 2, 0, -1)

        cleaned = clean_binary_mask(noisy, min_area_px=50)
        geom = extract_mask_geometry(cleaned)

        assert geom.centroid_px is not None, "Centroid should not be None"
        assert geom.bbox is not None, "Bounding box should not be None"
        assert geom.orientation_deg is not None, "Orientation should not be None"

        c_err = math.hypot(geom.centroid_px[0] - center[0], geom.centroid_px[1] - center[1])
        # Principal axis has 180-deg symmetry
        raw_diff = abs(geom.orientation_deg - angle_deg) % 180.0
        a_err = min(raw_diff, 180.0 - raw_diff)
        gt_area = float(cv2.countNonZero(gt_mask))
        area_err_pct = 100.0 * abs(geom.area_px - gt_area) / gt_area

        assert c_err < 1.5, f"Centroid error too high: {c_err:.3f} px"
        assert a_err < 1.5, f"Orientation error too high: {a_err:.3f} deg (got {geom.orientation_deg}, expected {angle_deg})"
        assert area_err_pct < 3.0, f"Area error too high: {area_err_pct:.2f}%"

        max_centroid_err = max(max_centroid_err, c_err)
        max_angle_err = max(max_angle_err, a_err)
        max_area_err_pct = max(max_area_err_pct, area_err_pct)

    return {
        "max_centroid_err_px": round(max_centroid_err, 3),
        "max_orientation_err_deg": round(max_angle_err, 3),
        "max_area_err_pct": round(max_area_err_pct, 3),
    }


def _render_synthetic_scene_frame(
    idx: int,
    w: int = 640,
    h: int = 480,
) -> Tuple[np.ndarray, Optional[Tuple[float, float]]]:
    """Generate a 640x480 tabletop frame with distractors and a moving/disappearing red target."""
    frame = np.full((h, w, 3), (205, 198, 188), dtype=np.uint8)
    # Subtle workbench grid texture
    for gx in range(0, w, 64):
        cv2.line(frame, (gx, 0), (gx, h), (192, 185, 176), 1)
    for gy in range(0, h, 64):
        cv2.line(frame, (0, gy), (w, gy), (192, 185, 176), 1)

    # Static distractors: blue cylinder (top-right) and green block (bottom-left)
    cv2.circle(frame, (510, 110), 32, (200, 95, 35), -1)
    cv2.rectangle(frame, (65, 345), (145, 420), (50, 165, 65), -1)

    target_gt: Optional[Tuple[float, float]] = None
    if idx < 45:
        u = idx / 44.0
        cx = 150.0 + 185.0 * u
        cy = 240.0 - 45.0 * math.sin(math.pi * u)
        angle = -20.0 + 55.0 * u
        target_gt = (cx, cy)
    elif idx >= 75:
        u = (idx - 75) / 44.0
        cx = 430.0 + 115.0 * u
        cy = 275.0 - 55.0 * u
        angle = 35.0 - 50.0 * u
        target_gt = (cx, cy)

    if target_gt is not None:
        box = cv2.boxPoints(((target_gt[0], target_gt[1]), (92.0, 44.0), angle))
        cv2.fillConvexPoly(frame, np.int32(np.round(box)), (35, 38, 215))  # BGR crimson red
        # Add minor highlight band so object has realistic internal detail
        cv2.circle(frame, (int(target_gt[0]), int(target_gt[1])), 6, (70, 75, 240), -1)

    return frame, target_gt


def test_end_to_end_video_and_cli() -> Dict[str, object]:
    """Run CLI `--video` end-to-end, verify tracks.jsonl, annotated.mp4, and LOST->REACQUIRING->TRACKING."""
    out_dir = REPO_ROOT / "candidate" / "vision" / "out"
    out_dir.mkdir(parents=True, exist_ok=True)
    sample_video = out_dir / "sample_clip.mp4"

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(sample_video), fourcc, 30.0, (640, 480))
    gt_centers: List[Optional[Tuple[float, float]]] = []
    for idx in range(120):
        frame, gt = _render_synthetic_scene_frame(idx)
        gt_centers.append(gt)
        writer.write(frame)
    writer.release()

    cmd = [
        sys.executable,
        str(REPO_ROOT / "candidate" / "vision" / "runner.py"),
        "--prompt",
        "the red energy module",
        "--video",
        str(sample_video),
        "--out-dir",
        str(out_dir),
        "--mode",
        "mock",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    cli_summary = json.loads(proc.stdout)

    tracks_file = out_dir / "tracks.jsonl"
    annotated_file = out_dir / "annotated.mp4"
    assert tracks_file.is_file(), "tracks.jsonl was not generated"
    assert annotated_file.is_file() and annotated_file.stat().st_size > 1000, "annotated.mp4 was not generated"

    # Wait briefly if background grounder needs any cleanup, then inspect all 120 records
    rows = [json.loads(line) for line in tracks_file.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(rows) == 120, f"Expected 120 track rows, got {len(rows)}"

    for row in rows:
        for key in TRACK_SCHEMA_KEYS:
            assert key in row, f"Missing schema key {key}"

    # Verify early tracking accuracy
    track_errors = []
    for idx in range(2, 43):
        r = rows[idx]
        assert r["status"] == "TRACKING", f"Frame {idx} expected TRACKING, got {r['status']}"
        assert r["area_px"] > 1500, f"Frame {idx} area too small: {r['area_px']}"
        err = math.hypot(r["centroid_px"][0] - gt_centers[idx][0], r["centroid_px"][1] - gt_centers[idx][1])
        assert err < 6.0, f"Frame {idx} centroid error {err:.2f} px >= 6 px"
        track_errors.append(err)

    # Verify absence segment produces LOST with zero area (no hallucination)
    lost_frames = [rows[i] for i in range(52, 74)]
    assert all(r["status"] == "LOST" for r in lost_frames), f"Expected LOST in absence window: {[r['status'] for r in lost_frames]}"
    assert all(r["area_px"] == 0 and r["centroid_px"] is None for r in lost_frames), "Hallucinated mask during LOST"

    # Verify LOST -> REACQUIRING -> TRACKING sequence after re-entry (frames 75..119)
    post_statuses = [rows[i]["status"] for i in range(70, 120)]
    assert "LOST" in post_statuses, "Missing LOST before re-entry"
    assert "REACQUIRING" in post_statuses, "Missing REACQUIRING transition on re-entry"
    assert "TRACKING" in post_statuses[-15:], "Did not re-acquire TRACKING after re-entry"
    # Verify order: first REACQUIRING after LOST, then TRACKING after REACQUIRING
    idx_lost = post_statuses.index("LOST")
    idx_reacq = post_statuses.index("REACQUIRING", idx_lost)
    idx_track = post_statuses.index("TRACKING", idx_reacq)
    assert idx_lost < idx_reacq < idx_track

    # Verify annotated.mp4 has 120 readable frames
    cap = cv2.VideoCapture(str(annotated_file))
    assert cap.isOpened(), "annotated.mp4 could not be opened"
    frame_count = 0
    while True:
        ok, _ = cap.read()
        if not ok:
            break
        frame_count += 1
    cap.release()
    assert frame_count == 120, f"Expected 120 frames in annotated.mp4, got {frame_count}"

    # Remove temporary raw clip so out/ stays focused on tracks.jsonl & annotated.mp4
    sample_video.unlink(missing_ok=True)

    return {
        "frames": len(rows),
        "mean_centroid_err_px": round(float(np.mean(track_errors)), 2),
        "cli_sustained_fps": cli_summary["sustained_fps"],
        "status_counts": cli_summary["status_counts"],
    }


def test_live_directory_and_functional_api() -> Dict[str, object]:
    """Verify `--live <frame_dir>` ingestion and top-level `process_frame(frame, ts, desc)`."""
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        frame_dir = tmp_path / "frames"
        out_dir = tmp_path / "out"
        frame_dir.mkdir()

        for i in range(15):
            img, _ = _render_synthetic_scene_frame(i)
            cv2.imwrite(str(frame_dir / f"frame_{i:04d}.png"), img)

        cmd = [
            sys.executable,
            str(REPO_ROOT / "candidate" / "vision" / "runner.py"),
            "--prompt",
            "the red energy module",
            "--live",
            str(frame_dir),
            "--out-dir",
            str(out_dir),
            "--mode",
            "mock",
            "--no-video-out",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        summary = json.loads(proc.stdout)
        assert summary["frames_processed"] == 15

    # Verify top-level functional API
    f0, _ = _render_synthetic_scene_frame(0)
    res0 = process_frame(f0, 0.0, "the red energy module")
    assert res0["status"] == "TRACKING" and res0["area_px"] > 1500
    return {"live_frames": summary["frames_processed"], "functional_api_status": res0["status"]}


def test_teleport_rejection() -> Dict[str, object]:
    """Verify impossible far-corner flash spikes are rejected rather than teleporting the mask."""
    pipeline = VisionPipeline(mode="mock", mock_latency_ms=5.0)
    f0, _ = _render_synthetic_scene_frame(0)
    r0 = pipeline.process_frame(f0, 0.0, "the red energy module")
    assert r0["status"] == "TRACKING"

    # Next frame: target disappears, fake red distractor flashes 420 px away
    spike_frame, _ = _render_synthetic_scene_frame(55)  # target absent
    cv2.rectangle(spike_frame, (540, 380), (620, 450), (35, 38, 215), -1)
    r1 = pipeline.process_frame(spike_frame, 33.3, "the red energy module")
    assert r1["area_px"] == 0 and r1["status"] != "TRACKING", (
        f"Teleport spike should be rejected, got status={r1['status']} area={r1['area_px']}"
    )
    return {"rejected_status": r1["status"], "rejected_area_px": r1["area_px"]}


def test_nonblocking_unreachable_api() -> Dict[str, object]:
    """Verify slow/unreachable VLM endpoint in api mode never blocks the frame loop."""
    pipeline = VisionPipeline(mode="api", wait_initial_grounding=False)
    pipeline.grounder = VisionGrounder(
        mode="api",
        api_url="http://127.0.0.1:1/v1/chat/completions",
        api_key="dummy-test-key",
        model="test-model",
        timeout_s=0.4,
    )
    frame, _ = _render_synthetic_scene_frame(0)
    latencies_ms: List[float] = []
    last_res = None
    for idx in range(10):
        t0 = time.perf_counter()
        last_res = pipeline.process_frame(frame, idx * 33.33, "the red energy module")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)

    avg_ms = float(np.mean(latencies_ms))
    assert avg_ms < 25.0, f"Frame loop blocked by unreachable API: avg={avg_ms:.2f}ms"
    assert last_res is not None and last_res["status"] == "LOST" and last_res["area_px"] == 0
    return {"avg_latency_ms": round(avg_ms, 3), "status": last_res["status"]}


def run_cpu_fps_benchmark(num_frames: int = 180) -> Dict[str, float]:
    """Benchmark sustained CPU FPS and latency across 640x480 frames with async mock grounding."""
    pipeline = VisionPipeline(mode="mock", mock_latency_ms=25.0)
    frames = [_render_synthetic_scene_frame(i % 45)[0] for i in range(num_frames)]

    # Warm up frame 0 initial grounding
    pipeline.process_frame(frames[0], 0.0, "the red energy module")

    latencies_ms: List[float] = []
    wall_start = time.perf_counter()
    for i in range(1, num_frames):
        t0 = time.perf_counter()
        pipeline.process_frame(frames[i], i * 33.33, "the red energy module")
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
    wall_total_s = time.perf_counter() - wall_start

    avg_ms = float(np.mean(latencies_ms))
    p95_ms = float(np.percentile(latencies_ms, 95))
    sustained_fps = (num_frames - 1) / wall_total_s

    assert sustained_fps >= 15.0, f"Sustained FPS {sustained_fps:.2f} < 15.0 FPS requirement"
    return {
        "frames_benchmarked": num_frames - 1,
        "avg_latency_ms": round(avg_ms, 3),
        "p95_latency_ms": round(p95_ms, 3),
        "sustained_fps": round(sustained_fps, 2),
    }


def main() -> int:
    results = {
        "synthetic_mask_geometry": test_synthetic_rotated_mask_geometry(),
        "end_to_end_video_cli": test_end_to_end_video_and_cli(),
        "live_dir_and_api": test_live_directory_and_functional_api(),
        "teleport_rejection": test_teleport_rejection(),
        "nonblocking_unreachable_api": test_nonblocking_unreachable_api(),
        "cpu_fps_benchmark": run_cpu_fps_benchmark(180),
    }
    print(json.dumps(results, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
