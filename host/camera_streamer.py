#!/usr/bin/env python3
"""Host-side Raspberry Pi Camera Module 3 streamer using picamera2 + ZeroMQ.

Runs directly on Raspberry Pi OS and publishes raw BGR frames to localhost
for the ROS 2 armod_camera bridge node inside Docker.
"""

import os
import struct
import zmq
from libcamera import controls
from picamera2 import Picamera2

WIDTH = 640
HEIGHT = 360  # 16:9 matches IMX708 sensor aspect ratio (no horizontal crop)
SENSOR_SIZE = (2304, 1296)  # 2x2 binned full-sensor mode (100% FOV, up to 56 fps)
FPS = 30.0
LENS_POSITION = 0.0  # Dioptres (1 / distance_m); 0.0 = infinity focus
PORT = int(os.environ.get("ARMOD_CAM_PORT", "5555"))


def main():
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.setsockopt(zmq.SNDHWM, 1)
    sock.bind(f"tcp://127.0.0.1:{PORT}")

    picam2 = Picamera2()
    # Note: in picamera2/libcamera, "RGB888" outputs [B, G, R] bytes in memory (OpenCV/ROS bgr8).
    config = picam2.create_video_configuration(
        main={"size": (WIDTH, HEIGHT), "format": "RGB888"},
        sensor={"output_size": SENSOR_SIZE},
        controls={
            "FrameRate": FPS,
            "AfMode": controls.AfModeEnum.Manual,
            "LensPosition": LENS_POSITION,
        },
    )
    picam2.configure(config)
    picam2.start()

    print(f"Streaming {WIDTH}x{HEIGHT} @ {FPS:.0f} fps (infinity focus) on tcp://127.0.0.1:{PORT}")

    try:
        while True:
            frame = picam2.capture_array("main")
            h, w = frame.shape[:2]
            sock.send(struct.pack("<HH", h, w) + frame.tobytes())
    except KeyboardInterrupt:
        print("\nStopping camera streamer...")
    finally:
        picam2.stop()
        sock.close()
        ctx.term()


if __name__ == "__main__":
    main()
