import os
import struct
import rclpy
import zmq
from rclpy.node import Node
from sensor_msgs.msg import Image


class CameraBridgeNode(Node):
    def __init__(self):
        super().__init__("camera_bridge")

        default_port = os.environ.get("ARMOD_CAM_PORT", "5555")
        self.declare_parameter("zmq_url", f"tcp://127.0.0.1:{default_port}")
        self.declare_parameter("topic", "/camera/image_raw")
        self.declare_parameter("frame_id", "camera_link")

        self.zmq_url = self.get_parameter("zmq_url").value
        self.topic = self.get_parameter("topic").value
        self.frame_id = self.get_parameter("frame_id").value

        self.pub = self.create_publisher(Image, self.topic, 10)

        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.SUB)
        self.sock.setsockopt(zmq.CONFLATE, 1)  # Always keep only the latest frame
        self.sock.setsockopt(zmq.SUBSCRIBE, b"")
        self.sock.setsockopt(zmq.RCVTIMEO, 500)
        self.sock.connect(self.zmq_url)

        self.get_logger().info(f"Listening on {self.zmq_url} -> publishing {self.topic}")

    def step(self):
        try:
            payload = self.sock.recv()
        except zmq.Again:
            return

        height, width = struct.unpack("<HH", payload[:4])

        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = self.frame_id
        msg.height = height
        msg.width = width
        msg.encoding = "bgr8"
        msg.is_bigendian = False
        msg.step = width * 3
        msg.data = payload[4:]
        self.pub.publish(msg)

    def close(self):
        self.sock.close()
        self.ctx.term()


def main(args=None):
    rclpy.init(args=args)
    node = CameraBridgeNode()
    try:
        while rclpy.ok():
            node.step()
            rclpy.spin_once(node, timeout_sec=0.0)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
