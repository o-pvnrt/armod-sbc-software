import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory("armod_bringup"),
        "config",
        "vision.yaml",
    )

    return LaunchDescription([
        Node(
            package="armod_vision",
            executable="face_detector",
            name="face_detector",
            parameters=[config],
            output="screen",
        ),
    ])
