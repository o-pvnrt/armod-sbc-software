import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    config = os.path.join(
        get_package_share_directory("armod_bringup"),
        "config",
        "face.yaml",
    )

    return LaunchDescription([
        Node(
            package="armod_face",
            executable="face_display",
            name="face_display",
            parameters=[config],
            output="screen",
        ),
    ])
