import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PointStamped
from rclpy.node import Node
from sensor_msgs.msg import Image


class FaceDetectorNode(Node):
    def __init__(self):
        super().__init__("face_detector")

        self.declare_parameter("image_topic", "/camera/image_raw")
        self.declare_parameter("face_topic", "/vision/face_position")
        self.declare_parameter("model_path", "/opt/armod/models/face_detection_yunet_2023mar.onnx")
        self.declare_parameter("detect_width", 320)
        self.declare_parameter("detect_height", 240)
        self.declare_parameter("score_threshold", 0.6)

        image_topic = self.get_parameter("image_topic").value
        face_topic = self.get_parameter("face_topic").value
        model_path = self.get_parameter("model_path").value
        self.detect_w = int(self.get_parameter("detect_width").value)
        self.detect_h = int(self.get_parameter("detect_height").value)
        score_threshold = float(self.get_parameter("score_threshold").value)

        self.detector = cv2.FaceDetectorYN.create(
            model=model_path,
            config="",
            input_size=(self.detect_w, self.detect_h),
            score_threshold=score_threshold,
        )

        self.pub = self.create_publisher(PointStamped, face_topic, 10)
        self.sub = self.create_subscription(Image, image_topic, self.on_image, 1)

        self.get_logger().info(
            f"YuNet ready ({self.detect_w}x{self.detect_h}): {image_topic} -> {face_topic}"
        )

    def on_image(self, msg: Image):
        frame = np.frombuffer(msg.data, dtype=np.uint8).reshape((msg.height, msg.width, 3))
        small = cv2.resize(frame, (self.detect_w, self.detect_h))

        _, faces = self.detector.detect(small)
        if faces is None or len(faces) == 0:
            return

        # Keep only the biggest face by bounding-box area (w * h)
        biggest = max(faces, key=lambda f: f[2] * f[3])
        x, y, w, h = biggest[:4]

        out = PointStamped()
        out.header = msg.header
        out.point.x = float((x + w / 2.0) / self.detect_w * 2.0 - 1.0)  # -1 (left) to +1 (right)
        out.point.y = float((y + h / 2.0) / self.detect_h * 2.0 - 1.0)  # -1 (top) to +1 (bottom)
        out.point.z = float(w / self.detect_w)  # relative face width (0 to 1)
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = FaceDetectorNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
