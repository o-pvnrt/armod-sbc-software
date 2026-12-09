FROM ros:jazzy-ros-base-noble

ENV DEBIAN_FRONTEND=noninteractive

# Install core build tools, Wi-Fi-friendly RMW (CycloneDDS), serial (STM32), and ZMQ (host camera bridge)
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3-colcon-common-extensions \
    python3-serial \
    python3-zmq \
    ros-jazzy-rmw-cyclonedds-cpp \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /ws

# Auto-source ROS 2 and workspace overlays for interactive `docker compose exec` shells
RUN echo 'source /opt/ros/jazzy/setup.bash' >> /root/.bashrc \
    && echo '[ -f /ws/install/setup.bash ] && source /ws/install/setup.bash' >> /root/.bashrc

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
