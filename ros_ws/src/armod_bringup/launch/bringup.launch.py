import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def generate_launch_description():
    launch_dir = os.path.join(get_package_share_directory("armod_bringup"), "launch")

    return LaunchDescription([
        DeclareLaunchArgument(
            "launch_face",
            default_value="true",
            description="Launch the animated eyes face display node.",
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, "camera.launch.py"))
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, "vision.launch.py"))
        ),
        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(os.path.join(launch_dir, "face.launch.py")),
            condition=IfCondition(LaunchConfiguration("launch_face")),
        ),
    ])
