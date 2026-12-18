from setuptools import find_packages, setup

package_name = "armod_face"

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
    description="Expressive 60 FPS Pygame animated eyes display tracking /vision/face_position.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "face_display = armod_face.face_display_node:main",
        ],
    },
)
