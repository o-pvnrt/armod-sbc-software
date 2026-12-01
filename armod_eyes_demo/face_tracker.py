"""Background webcam face tracker using OpenCV's YuNet detector.

Designed to stay completely independent of any GUI/rendering library so it can
later be wrapped directly into an ``armod_vision`` ROS 2 node.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

from model_utils import DEFAULT_MODEL_PATH, ensure_yunet_model


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


@dataclass(frozen=True)
class FaceObservation:
    """Immutable snapshot produced by FaceTracker for downstream consumers."""

    detected: bool = False
    tx: float = 0.0  # Normalized horizontal target in [-1.0, 1.0] (-1=left, +1=right)
    ty: float = 0.0  # Normalized vertical target in [-1.0, 1.0] (-1=top, +1=bottom)
    confidence: float = 0.0
    bbox: Optional[tuple[int, int, int, int]] = None  # Primary face (x, y, w, h)
    all_bboxes: tuple[tuple[int, int, int, int], ...] = ()
    landmarks: Optional[tuple[tuple[int, int], ...]] = None
    last_seen_time: float = 0.0  # time.monotonic() of most recent detection
    camera_fps: float = 0.0
    flip_x: bool = True
    flip_y: bool = False
    detect_width: int = 320
    detect_height: int = 240
    debug_frame_rgb: Optional[np.ndarray] = None


class FaceTracker:
    """Captures frames from a V4L2/USB webcam and tracks the largest face via YuNet."""

    def __init__(
        self,
        camera_index: int = 0,
        capture_size: tuple[int, int] = (640, 480),
        detect_size: tuple[int, int] = (320, 240),
        model_path: Path | str = DEFAULT_MODEL_PATH,
        score_threshold: float = 0.6,
        nms_threshold: float = 0.3,
        top_k: int = 5000,
        flip_x: bool = True,
        flip_y: bool = False,
        capture_debug: bool = False,
    ) -> None:
        self.camera_index = camera_index
        self.capture_width, self.capture_height = capture_size
        self.detect_width, self.detect_height = detect_size
        self.model_path = Path(model_path)
        self.score_threshold = score_threshold
        self.nms_threshold = nms_threshold
        self.top_k = top_k

        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._cap: Optional[cv2.VideoCapture] = None
        self._detector: Optional[cv2.FaceDetectorYN] = None

        self._flip_x = bool(flip_x)
        self._flip_y = bool(flip_y)
        self._capture_debug = bool(capture_debug)

        self._observation = FaceObservation(
            flip_x=self._flip_x,
            flip_y=self._flip_y,
            detect_width=self.detect_width,
            detect_height=self.detect_height,
        )

    def start(self) -> None:
        """Ensure model exists, open webcam, initialize YuNet, and start worker thread."""
        if self._thread is not None and self._thread.is_alive():
            return

        resolved_model = ensure_yunet_model(self.model_path)

        detector = cv2.FaceDetectorYN.create(
            str(resolved_model),
            "",
            (self.detect_width, self.detect_height),
            self.score_threshold,
            self.nms_threshold,
            self.top_k,
        )
        if detector is None:
            raise RuntimeError(f"Failed to load YuNet model from {resolved_model}")

        cap = self._open_camera(self.camera_index)
        if cap is None or not cap.isOpened():
            raise RuntimeError(
                f"Failed to open camera index {self.camera_index} (/dev/video{self.camera_index})."
            )

        self._detector = detector
        self._cap = cap
        self._stop_event.clear()

        self._thread = threading.Thread(
            target=self._run_loop,
            name="armod-face-tracker",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop background tracking thread and release camera cleanly."""
        self._stop_event.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        if self._cap is not None:
            try:
                self._cap.release()
            except Exception:
                pass
            self._cap = None
        self._detector = None

    def __enter__(self) -> FaceTracker:
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.stop()

    def get_observation(self) -> FaceObservation:
        """Return the latest thread-safe face tracking observation."""
        with self._lock:
            return self._observation

    def toggle_flip_x(self) -> bool:
        """Invert horizontal tracking axis live and return the new state."""
        with self._lock:
            self._flip_x = not self._flip_x
            self._observation = FaceObservation(
                detected=self._observation.detected,
                tx=-self._observation.tx,
                ty=self._observation.ty,
                confidence=self._observation.confidence,
                bbox=self._observation.bbox,
                all_bboxes=self._observation.all_bboxes,
                landmarks=self._observation.landmarks,
                last_seen_time=self._observation.last_seen_time,
                camera_fps=self._observation.camera_fps,
                flip_x=self._flip_x,
                flip_y=self._flip_y,
                detect_width=self.detect_width,
                detect_height=self.detect_height,
                debug_frame_rgb=self._observation.debug_frame_rgb,
            )
            return self._flip_x

    def toggle_flip_y(self) -> bool:
        """Invert vertical tracking axis live and return the new state."""
        with self._lock:
            self._flip_y = not self._flip_y
            self._observation = FaceObservation(
                detected=self._observation.detected,
                tx=self._observation.tx,
                ty=-self._observation.ty,
                confidence=self._observation.confidence,
                bbox=self._observation.bbox,
                all_bboxes=self._observation.all_bboxes,
                landmarks=self._observation.landmarks,
                last_seen_time=self._observation.last_seen_time,
                camera_fps=self._observation.camera_fps,
                flip_x=self._flip_x,
                flip_y=self._flip_y,
                detect_width=self.detect_width,
                detect_height=self.detect_height,
                debug_frame_rgb=self._observation.debug_frame_rgb,
            )
            return self._flip_y

    def set_capture_debug(self, enabled: bool) -> None:
        """Enable or disable debug preview frame copying."""
        with self._lock:
            self._capture_debug = bool(enabled)

    def _open_camera(self, index: int) -> Optional[cv2.VideoCapture]:
        cap = cv2.VideoCapture(index, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(index)
        if not cap.isOpened():
            cap.release()
            return None

        # Configure Logitech C270 for low-latency 640x480 @ 30fps
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.capture_width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.capture_height)
        cap.set(cv2.CAP_PROP_FPS, 30)
        cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)
        return cap

    def _run_loop(self) -> None:
        cap = self._cap
        detector = self._detector
        if cap is None or detector is None:
            return

        fps_ema = 0.0
        prev_time = time.monotonic()
        last_seen_time = 0.0
        last_tx = 0.0
        last_ty = 0.0
        dw, dh = self.detect_width, self.detect_height

        while not self._stop_event.is_set():
            ok, frame = cap.read()
            if not ok or frame is None:
                time.sleep(0.015)
                continue

            now = time.monotonic()
            dt = now - prev_time
            prev_time = now
            if dt > 0.0:
                inst_fps = 1.0 / dt
                fps_ema = inst_fps if fps_ema == 0.0 else (0.85 * fps_ema + 0.15 * inst_fps)

            if frame.shape[1] != dw or frame.shape[0] != dh:
                small = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
            else:
                small = frame

            _, faces = detector.detect(small)

            with self._lock:
                flip_x = self._flip_x
                flip_y = self._flip_y
                capture_debug = self._capture_debug

            detected = False
            tx = last_tx
            ty = last_ty
            confidence = 0.0
            primary_bbox: Optional[tuple[int, int, int, int]] = None
            primary_landmarks: Optional[tuple[tuple[int, int], ...]] = None
            all_bboxes: list[tuple[int, int, int, int]] = []

            if faces is not None and len(faces) > 0:
                best_area = -1.0
                best_row: Optional[np.ndarray] = None

                for row in faces:
                    x, y, w, h = float(row[0]), float(row[1]), float(row[2]), float(row[3])
                    area = w * h
                    bx, by, bw, bh = int(round(x)), int(round(y)), int(round(w)), int(round(h))
                    all_bboxes.append((bx, by, bw, bh))
                    if area > best_area:
                        best_area = area
                        best_row = row

                if best_row is not None:
                    detected = True
                    x, y, w, h = (
                        float(best_row[0]),
                        float(best_row[1]),
                        float(best_row[2]),
                        float(best_row[3]),
                    )
                    confidence = float(best_row[14])

                    cx = x + 0.5 * w
                    cy = y + 0.5 * h

                    nx = _clamp(((cx / dw) - 0.5) * 2.0, -1.0, 1.0)
                    ny = _clamp(((cy / dh) - 0.5) * 2.0, -1.0, 1.0)

                    tx = -nx if flip_x else nx
                    ty = -ny if flip_y else ny

                    last_tx = tx
                    last_ty = ty
                    last_seen_time = now

                    primary_bbox = (
                        int(round(x)),
                        int(round(y)),
                        int(round(w)),
                        int(round(h)),
                    )
                    primary_landmarks = tuple(
                        (int(round(float(best_row[4 + i * 2]))), int(round(float(best_row[5 + i * 2]))))
                        for i in range(5)
                    )

            debug_frame_rgb: Optional[np.ndarray] = None
            mapped_primary_bbox = primary_bbox
            mapped_all_bboxes = tuple(all_bboxes)
            mapped_landmarks = primary_landmarks

            if capture_debug:
                preview = small
                if flip_x and flip_y:
                    preview = cv2.flip(preview, -1)
                elif flip_x:
                    preview = cv2.flip(preview, 1)
                elif flip_y:
                    preview = cv2.flip(preview, 0)
                debug_frame_rgb = cv2.cvtColor(preview, cv2.COLOR_BGR2RGB)

                def _map_box(box: tuple[int, int, int, int]) -> tuple[int, int, int, int]:
                    bx, by, bw, bh = box
                    if flip_x:
                        bx = dw - (bx + bw)
                    if flip_y:
                        by = dh - (by + bh)
                    return (bx, by, bw, bh)

                if primary_bbox is not None:
                    mapped_primary_bbox = _map_box(primary_bbox)
                mapped_all_bboxes = tuple(_map_box(b) for b in all_bboxes)
                if primary_landmarks is not None:
                    mapped_landmarks = tuple(
                        (
                            (dw - lx) if flip_x else lx,
                            (dh - ly) if flip_y else ly,
                        )
                        for lx, ly in primary_landmarks
                    )

            obs = FaceObservation(
                detected=detected,
                tx=tx,
                ty=ty,
                confidence=confidence,
                bbox=mapped_primary_bbox,
                all_bboxes=mapped_all_bboxes,
                landmarks=mapped_landmarks,
                last_seen_time=last_seen_time,
                camera_fps=fps_ema,
                flip_x=flip_x,
                flip_y=flip_y,
                detect_width=dw,
                detect_height=dh,
                debug_frame_rgb=debug_frame_rgb,
            )
            with self._lock:
                self._observation = obs
