from setuptools import find_packages, setup

package_name = "armod_camera"

setup(
    name=package_name,
    version="0.1.0",
    packages=find_packages(exclude=["test"]),
    data_files=[
        ("share/ament_index/resource_index/packages", ["resource/" + package_name]),
        ("share/" + package_name, ["package.xml"]),
    ],
    install_requires=["setuptools"],
    zip_safe=True,
    maintainer="ARMoD",
    maintainer_email="armod@example.com",
    description="ROS 2 bridge node receiving Raspberry Pi Camera frames from the host over ZeroMQ.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "camera_bridge = armod_camera.camera_bridge_node:main",
        ],
    },
)
