from setuptools import find_packages, setup

package_name = "armod_vision"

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
    description="Lightweight YuNet face detector publishing the largest detected face position.",
    license="MIT",
    entry_points={
        "console_scripts": [
            "face_detector = armod_vision.face_detector_node:main",
        ],
    },
)
