"""ROS 2 node rendering ARMoD's animated face eyes driven by /vision/face_position."""

from __future__ import annotations

import signal
import time
from typing import Optional

import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from rclpy.subscription import Subscription
from sensor_msgs.msg import Image

from armod_face.eye_renderer import EyeRenderer, GazeObservation, RendererConfig


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class FaceDisplayNode(Node):
    """Subscribes to /vision/face_position and renders animated eyes via Pygame."""

    def __init__(self) -> None:
        super().__init__("face_display")

        self.declare_parameter("face_topic", "/vision/face_position")
        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("fullscreen", True)
        self.declare_parameter("window_width", 1280)
        self.declare_parameter("window_height", 720)
        self.declare_parameter("target_fps", 60)
        self.declare_parameter("debug", False)
        self.declare_parameter("flip_x", True)
        self.declare_parameter("flip_y", False)
        self.declare_parameter("face_timeout_sec", 0.35)
        self.declare_parameter("idle_timeout_sec", 2.0)
        self.declare_parameter("track_smoothing_tau", 0.085)
        self.declare_parameter("idle_smoothing_tau", 0.24)
        self.declare_parameter("blink_interval_min", 3.0)
        self.declare_parameter("blink_interval_max", 6.0)
        self.declare_parameter("camera_hfov_deg", 66.0)
        self.declare_parameter("eye_separation_m", 0.068)
        self.declare_parameter("gaze_gain", 1.0)
        self.declare_parameter("vergence_scale", 1.2)
        self.declare_parameter("sclera_shift_gain", 0.03)
        self.declare_parameter("gaze_offset_x", 0.0)
        self.declare_parameter("gaze_offset_y", 0.0)

        self._face_topic = str(self.get_parameter("face_topic").value)
        self._image_topic = str(self.get_parameter("image_topic").value)
        self._flip_x = bool(self.get_parameter("flip_x").value)
        self._flip_y = bool(self.get_parameter("flip_y").value)
        self._face_timeout_sec = float(self.get_parameter("face_timeout_sec").value)
        debug_enabled = bool(self.get_parameter("debug").value)

        self.renderer_config = RendererConfig(
            fullscreen=bool(self.get_parameter("fullscreen").value),
            window_size=(
                int(self.get_parameter("window_width").value),
                int(self.get_parameter("window_height").value),
            ),
            target_fps=int(self.get_parameter("target_fps").value),
            debug=debug_enabled,
            track_smoothing_tau=float(self.get_parameter("track_smoothing_tau").value),
            idle_smoothing_tau=float(self.get_parameter("idle_smoothing_tau").value),
            idle_timeout_sec=float(self.get_parameter("idle_timeout_sec").value),
            blink_interval_min=float(self.get_parameter("blink_interval_min").value),
            blink_interval_max=float(self.get_parameter("blink_interval_max").value),
            camera_hfov_deg=float(self.get_parameter("camera_hfov_deg").value),
            eye_separation_m=float(self.get_parameter("eye_separation_m").value),
            gaze_gain=float(self.get_parameter("gaze_gain").value),
            vergence_scale=float(self.get_parameter("vergence_scale").value),
            sclera_shift_gain=float(self.get_parameter("sclera_shift_gain").value),
            gaze_offset_x=float(self.get_parameter("gaze_offset_x").value),
            gaze_offset_y=float(self.get_parameter("gaze_offset_y").value),
        )

        # Latest face state
        self._tx = 0.0
        self._ty = 0.0
        self._face_size = 0.0
        self._last_seen_time = 0.0
        self._face_fps_ema = 0.0
        self._debug_frame_rgb: Optional[np.ndarray] = None

        self._face_sub = self.create_subscription(
            PointStamped, self._face_topic, self._on_face, 1
        )
        self._image_sub: Optional[Subscription] = None
        if debug_enabled:
            self._enable_image_subscription(True)

        self.get_logger().info(
            f"Face display ready: subscribing to {self._face_topic} "
            f"(fullscreen={self.renderer_config.fullscreen}, "
            f"flip_x={self._flip_x}, flip_y={self._flip_y}, debug={debug_enabled})"
        )

    def _enable_image_subscription(self, enabled: bool) -> None:
        if enabled and self._image_sub is None:
            self._image_sub = self.create_subscription(
                Image, self._image_topic, self._on_image, 1
            )
            self.get_logger().info(f"Debug preview enabled: subscribed to {self._image_topic}")
        elif not enabled and self._image_sub is not None:
            self.destroy_subscription(self._image_sub)
            self._image_sub = None
            self._debug_frame_rgb = None
            self.get_logger().info("Debug preview disabled: unsubscribed from camera topic")

    def _on_face(self, msg: PointStamped) -> None:
        now = time.monotonic()
        if self._last_seen_time > 0.0:
            dt = now - self._last_seen_time
            if 1e-4 < dt <= self._face_timeout_sec * 2.0:
                inst_fps = 1.0 / dt
                self._face_fps_ema = (
                    inst_fps
                    if self._face_fps_ema == 0.0
                    else (0.85 * self._face_fps_ema + 0.15 * inst_fps)
                )
            else:
                self._face_fps_ema = 0.0

        nx = _clamp(float(msg.point.x), -1.0, 1.0)
        ny = _clamp(float(msg.point.y), -1.0, 1.0)

        self._tx = -nx if self._flip_x else nx
        self._ty = -ny if self._flip_y else ny
        self._face_size = _clamp(float(msg.point.z), 0.0, 1.0)
        self._last_seen_time = now

    def _on_image(self, msg: Image) -> None:
        if msg.encoding not in ("bgr8", "rgb8"):
            return
        expected_bytes = msg.height * msg.width * 3
        if len(msg.data) < expected_bytes:
            return

        frame = np.frombuffer(msg.data, dtype=np.uint8, count=expected_bytes).reshape(
            (msg.height, msg.width, 3)
        )
        if msg.encoding == "bgr8":
            self._debug_frame_rgb = np.ascontiguousarray(frame[:, :, ::-1])
        else:
            self._debug_frame_rgb = np.array(frame, copy=True)

    def toggle_flip_x(self) -> bool:
        self._flip_x = not self._flip_x
        self._tx = -self._tx
        self.get_logger().info(f"flip_x = {self._flip_x}")
        return self._flip_x

    def toggle_flip_y(self) -> bool:
        self._flip_y = not self._flip_y
        self._ty = -self._ty
        self.get_logger().info(f"flip_y = {self._flip_y}")
        return self._flip_y

    def set_debug(self, enabled: bool) -> None:
        self._enable_image_subscription(enabled)

    def build_observation(self) -> GazeObservation:
        now = time.monotonic()
        detected = (
            self._last_seen_time > 0.0
            and (now - self._last_seen_time) <= self._face_timeout_sec
        )
        return GazeObservation(
            detected=detected,
            tx=self._tx,
            ty=self._ty,
            face_size=self._face_size if detected else 0.0,
            last_seen_time=self._last_seen_time,
            face_topic_fps=self._face_fps_ema if detected else 0.0,
            flip_x=self._flip_x,
            flip_y=self._flip_y,
            debug_frame_rgb=self._debug_frame_rgb,
        )


def main(args=None) -> None:
    rclpy.init(args=args)
    node = FaceDisplayNode()

    stop_requested = False

    def _handle_sigterm(_signum, _frame) -> None:
        nonlocal stop_requested
        stop_requested = True

    signal.signal(signal.SIGTERM, _handle_sigterm)

    renderer = EyeRenderer(
        config=node.renderer_config,
        on_toggle_flip_x=node.toggle_flip_x,
        on_toggle_flip_y=node.toggle_flip_y,
        on_toggle_debug=node.set_debug,
    )

    try:
        renderer.init()
        dt = 1.0 / max(1, node.renderer_config.target_fps)

        while rclpy.ok() and not stop_requested:
            # Drain any pending ROS 2 callbacks (face position, optional debug image)
            for _ in range(4):
                rclpy.spin_once(node, timeout_sec=0.0)

            if not renderer.process_events():
                break

            obs = node.build_observation()
            renderer.update(dt, obs)
            dt = renderer.render(obs)
    except KeyboardInterrupt:
        pass
    finally:
        renderer.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
