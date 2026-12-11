# Level 3 — Live Prompt-Driven Object Segmentation & Localization

Modular computer vision pipeline in `candidate/vision/` that locates, segments, cleans, and tracks any plain-English target object at high CPU FPS from either a complete video file (`--video`) or a live stream (`--live`).

## Architecture
- [`grounder.py`](./grounder.py) — `VisionGrounder`: non-blocking background worker thread supporting OpenAI-compatible Chat Completions and Gemini REST (`VISION_API_URL`, `VISION_API_KEY`, `VISION_MODEL`), plus an offline/mock visual & JSON mode (`--mode mock` or automatic fallback when no key is set).
- [`segmenter_tracker.py`](./segmenter_tracker.py) — `SegmenterTracker`, `clean_binary_mask`, `extract_mask_geometry`: learns a Lab + HSV foreground/background appearance model from grounded ROIs, segments within velocity-predicted search windows, cleans binary masks via morphological open/close and connected-component selection, rejects impossible teleports/area spikes, and tracks `TRACKING` / `REACQUIRING` / `LOST` states.
- [`runner.py`](./runner.py) — `VisionPipeline`, `process_frame(frame, timestamp, description) -> result`, and CLI generating `tracks.jsonl` and `annotated.mp4`.
- [`test_and_benchmark.py`](./test_and_benchmark.py) — Synthetic rotated-shape geometry tests, end-to-end `--video` and `--live` verification, teleport rejection test, and CPU FPS benchmark.

## Setup (< 2 Minutes)
1. Install Python dependencies (Python 3.10+):
   ```bash
   pip install -r candidate/vision/requirements.txt
   ```
2. Optional live VLM/LLM API drop-in (zero code edits):
   ```bash
   cp candidate/vision/.env.example candidate/vision/.env
   # Edit candidate/vision/.env with VISION_API_URL, VISION_API_KEY, VISION_MODEL
   ```
   Supported endpoints:
   - **OpenAI-compatible**: `VISION_API_URL=https://api.openai.com/v1/chat/completions`, `VISION_MODEL=gpt-4o-mini`
   - **Gemini REST**: `VISION_API_URL=https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent`, `VISION_MODEL=gemini-2.5-flash`

## Usage
- **Run verification & CPU FPS benchmark** (generates `candidate/vision/out/tracks.jsonl` and `candidate/vision/out/annotated.mp4`):
  ```bash
  python candidate/vision/test_and_benchmark.py
  ```
- **Complete video file**:
  ```bash
  python candidate/vision/runner.py --prompt "the red coffee mug near the left edge" --video path/to/video.mp4
  ```
- **Live stream (webcam index, frame directory, or RTSP/HTTP stream)**:
  ```bash
  python candidate/vision/runner.py --prompt "the silver wrench" --live 0 --max-frames 300
  python candidate/vision/runner.py --prompt "the silver wrench" --live path/to/frame_dir
  ```
- **Python API**:
  ```python
  from candidate.vision import VisionPipeline, process_frame

  pipeline = VisionPipeline(mode="auto")
  result = pipeline.process_frame(frame_bgr, timestamp_ms, "the red coffee mug")
  ```
