#!/usr/bin/env python3
"""Live MJPEG browser viewer for ARMoD camera and face detection topics.

Run inside the armod-core container:
    python3 /scripts/camera_viewer.py

Then open http://armod.local:8080 (or http://<pi-ip>:8080) in a browser.
"""

import argparse
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import Image


class CameraViewerNode(Node):
    def __init__(self, image_topic: str, face_topic: str, jpeg_quality: int):
        super().__init__("camera_viewer")
        self.jpeg_quality = jpeg_quality
        self.latest_jpg = None
        self.last_face = None
        self.cond = threading.Condition()

        self.create_subscription(Image, image_topic, self.on_image, 1)
        self.create_subscription(PointStamped, face_topic, self.on_face, 1)
        self.get_logger().info(f"Subscribing to {image_topic} and {face_topic}")

    def on_face(self, msg: PointStamped):
        self.last_face = (msg.point.x, msg.point.y, msg.point.z, time.monotonic())

    def on_image(self, msg: Image):
        img = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3)).copy()

        if self.last_face and (time.monotonic() - self.last_face[3]) < 0.5:
            fx, fy, fz, _ = self.last_face
            h, w = img.shape[:2]
            cx = int((fx + 1.0) * 0.5 * w)
            cy = int((fy + 1.0) * 0.5 * h)
            r = max(10, int(fz * w * 0.5))
            cv2.rectangle(img, (cx - r, cy - r), (cx + r, cy + r), (0, 255, 0), 2)
            cv2.circle(img, (cx, cy), 4, (0, 255, 0), -1)
            cv2.putText(
                img,
                f"x={fx:+.2f} y={fy:+.2f} z={fz:.2f}",
                (10, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.7,
                (0, 255, 0),
                2,
            )

        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality])
        if ok:
            with self.cond:
                self.latest_jpg = buf.tobytes()
                self.cond.notify_all()


def make_handler(node: CameraViewerNode):
    class MjpegHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.end_headers()
            try:
                while True:
                    with node.cond:
                        node.cond.wait(timeout=1.0)
                        jpg = node.latest_jpg
                    if jpg:
                        self.wfile.write(
                            b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + jpg + b"\r\n"
                        )
            except (BrokenPipeError, ConnectionResetError):
                pass

        def log_message(self, format, *args):
            pass

    return MjpegHandler


def main():
    parser = argparse.ArgumentParser(description="Live MJPEG viewer for ARMoD camera + vision")
    parser.add_argument("--port", type=int, default=8080, help="HTTP port (default: 8080)")
    parser.add_argument("--image-topic", default="/camera/image_raw")
    parser.add_argument("--face-topic", default="/vision/face_position")
    parser.add_argument("--quality", type=int, default=75, help="JPEG quality 1-100")
    args = parser.parse_args()

    rclpy.init()
    node = CameraViewerNode(args.image_topic, args.face_topic, args.quality)
    server = ThreadingHTTPServer(("0.0.0.0", args.port), make_handler(node))
    threading.Thread(target=server.serve_forever, daemon=True).start()

    print(f"Live stream ready: http://armod.local:{args.port} (or http://<pi-ip>:{args.port})")
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        server.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
