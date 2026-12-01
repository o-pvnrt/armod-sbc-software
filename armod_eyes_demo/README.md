# ARMOD Eyes Demo

Standalone Python face-tracking animated eyes demo for Raspberry Pi 5 + 7" Raspberry Pi Touch Display 2 (1280x720 landscape) + Logitech C270 USB webcam (`/dev/video0`).

## Architecture (ROS 2 Ready)

- `model_utils.py` — Automatically downloads OpenCV Zoo `face_detection_yunet_2023mar.onnx` into `models/` if missing.
- `face_tracker.py` — `FaceTracker` (no GUI dependency; ready to wrap into an `armod_vision` ROS 2 node). Captures 640x480 from `/dev/video0`, runs YuNet on 320x240 in a background thread, and emits normalized `(tx, ty)` in `[-1.0, 1.0]`.
- `eye_renderer.py` — `EyeRenderer` (no OpenCV dependency; ready to wrap into an `armod_face` ROS 2 node). 60 FPS fullscreen Pygame renderer with exponential smoothing, natural blinking, idle recentering/glances, and optional debug overlay.
- `main.py` — CLI entry point connecting `FaceTracker` and `EyeRenderer`.
- `run.sh` — SSH-friendly launcher that activates `.venv` and sets `XDG_RUNTIME_DIR` and `WAYLAND_DISPLAY=wayland-0`.

## Running

```bash
cd ~/armod_eyes_demo
./run.sh
```

With live camera preview, face box, and FPS overlay:

```bash
./run.sh --debug
```

### Useful Options & Live Controls

- `--flip-x` / press `X`: invert horizontal axis (flipped by default so moving to your left makes the eyes look left).
- `--flip-y` / press `Y`: invert vertical axis (for upside-down camera mounting).
- `--debug` / press `D`: toggle camera preview & telemetry overlay.
- `ESC`, `Q`, or tap the **top-right corner** of the touchscreen: exit cleanly.
