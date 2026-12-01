#!/usr/bin/env python3
"""Standalone ARMOD face-tracking animated eyes demo for Raspberry Pi 5."""

from __future__ import annotations

import argparse
import signal
import sys
import time
from pathlib import Path

from eye_renderer import EyeRenderer, RendererConfig
from face_tracker import FaceTracker
from model_utils import DEFAULT_MODEL_PATH


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Track a person's face with OpenCV YuNet and render animated eyes "
            "fullscreen on the 7\" Raspberry Pi Touch Display 2."
        )
    )
    parser.add_argument(
        "--camera",
        type=int,
        default=0,
        help="V4L2 camera index (default: 0 for /dev/video0).",
    )
    parser.add_argument(
        "--capture-width",
        type=int,
        default=640,
        help="Webcam capture width (default: 640).",
    )
    parser.add_argument(
        "--capture-height",
        type=int,
        default=480,
        help="Webcam capture height (default: 480).",
    )
    parser.add_argument(
        "--detect-width",
        type=int,
        default=320,
        help="Downscaled frame width for YuNet detection (default: 320).",
    )
    parser.add_argument(
        "--detect-height",
        type=int,
        default=240,
        help="Downscaled frame height for YuNet detection (default: 240).",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=DEFAULT_MODEL_PATH,
        help=f"Path to YuNet ONNX model (default: {DEFAULT_MODEL_PATH}).",
    )
    parser.add_argument(
        "--score-threshold",
        type=float,
        default=0.6,
        help="YuNet face detection confidence threshold (default: 0.6).",
    )
    parser.add_argument(
        "--flip-x",
        action="store_true",
        help=(
            "Invert horizontal tracking axis relative to default "
            "(horizontal is flipped by default so eyes follow you naturally)."
        ),
    )
    parser.add_argument(
        "--flip-y",
        action="store_true",
        help="Invert vertical tracking axis (useful if camera is mounted upside down).",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=60,
        help="Target Pygame render FPS (default: 60).",
    )
    parser.add_argument(
        "--debug",
        action="store_true",
        help="Overlay a small camera preview with YuNet face box and FPS in the corner.",
    )
    parser.add_argument(
        "--windowed",
        action="store_true",
        help="Run in a 1280x720 window instead of fullscreen.",
    )
    parser.add_argument(
        "--duration",
        type=float,
        default=0.0,
        help="Optional auto-exit duration in seconds (0 = run until user exits).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)

    # Horizontal X is flipped by default so moving to your left makes eyes look left.
    flip_x = not args.flip_x
    flip_y = bool(args.flip_y)

    stop_requested = False

    def _handle_signal(signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    tracker = FaceTracker(
        camera_index=args.camera,
        capture_size=(args.capture_width, args.capture_height),
        detect_size=(args.detect_width, args.detect_height),
        model_path=args.model,
        score_threshold=args.score_threshold,
        flip_x=flip_x,
        flip_y=flip_y,
        capture_debug=args.debug,
    )

    renderer_config = RendererConfig(
        fullscreen=not args.windowed,
        window_size=(1280, 720),
        target_fps=args.fps,
        debug=args.debug,
    )

    def _on_flip_x() -> bool:
        val = tracker.toggle_flip_x()
        print(f"[control] flip_x = {val}")
        return val

    def _on_flip_y() -> bool:
        val = tracker.toggle_flip_y()
        print(f"[control] flip_y = {val}")
        return val

    def _on_debug(enabled: bool) -> None:
        tracker.set_capture_debug(enabled)
        print(f"[control] debug = {enabled}")

    renderer = EyeRenderer(
        config=renderer_config,
        on_toggle_flip_x=_on_flip_x,
        on_toggle_flip_y=_on_flip_y,
        on_toggle_debug=_on_debug,
    )

    try:
        tracker.start()
        renderer.init()

        start_time = time.monotonic()
        dt = 1.0 / max(1, args.fps)

        while not stop_requested:
            if not renderer.process_events():
                break
            if args.duration > 0.0 and (time.monotonic() - start_time) >= args.duration:
                break

            obs = tracker.get_observation()
            renderer.update(dt, obs)
            dt = renderer.render(obs)

    except KeyboardInterrupt:
        pass
    finally:
        renderer.shutdown()
        tracker.stop()

    return 0


if __name__ == "__main__":
    sys.exit(main())
