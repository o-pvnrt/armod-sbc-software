FROM ros:jazzy-ros-base-noble

ENV DEBIAN_FRONTEND=noninteractive

# Install core build tools, CycloneDDS, serial (STM32), ZMQ (camera bridge), vision, and Pygame/Wayland face display deps
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    fonts-dejavu-core \
    libegl-mesa0 \
    libegl1 \
    libgl1 \
    libgl1-mesa-dri \
    libgles2 \
    libglx-mesa0 \
    libwayland-client0 \
    libwayland-cursor0 \
    libwayland-egl1 \
    libxkbcommon0 \
    python3-colcon-common-extensions \
    python3-numpy \
    python3-pip \
    python3-pygame \
    python3-serial \
    python3-zmq \
    ros-jazzy-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

# Install OpenCV >= 4.8 (needed for YuNet 2023mar) while keeping system NumPy 1.26 intact
RUN pip3 install --no-cache-dir --break-system-packages --no-deps "opencv-python-headless<4.12"

# Download YuNet face detection model (~228 KB)
RUN mkdir -p /opt/armod/models && curl -fsSL \
    -o /opt/armod/models/face_detection_yunet_2023mar.onnx \
    https://github.com/opencv/opencv_zoo/raw/refs/heads/main/models/face_detection_yunet/face_detection_yunet_2023mar.onnx

WORKDIR /ws

# Auto-source ROS 2 and workspace overlays for interactive `docker compose exec` shells
RUN echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc \
    && echo '[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash' >> /root/.bashrc

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
