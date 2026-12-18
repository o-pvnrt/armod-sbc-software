# ARMoD SBC Software (`armod-software`)

ROS 2 Jazzy software stack for the ARMoD Raspberry Pi 5, packaged with Docker Compose on top of Raspberry Pi OS (64-bit).

## Quickstart on Raspberry Pi 5

### 1. Install Docker (One-Time)
```bash
curl -fsSL https://get.docker.com | sh
sudo usermod -aG docker $USER
newgrp docker
```

### 2. Configure Local Environment
```bash
cp .env.example .env
```

### 3. Build & Start in Dev Mode
```bash
docker compose -f docker-compose.yml -f docker-compose.dev.yml build
docker compose -f docker-compose.yml -f docker-compose.dev.yml up -d
```

### 4. Start the Camera Streamer (on Raspberry Pi Host)
Install host dependencies (one-time) and start the Pi Camera 3 streamer:
```bash
sudo apt update && sudo apt install -y python3-picamera2 python3-zmq
python3 host/camera_streamer.py
```

### 5. Build & Launch in the Container
In a second terminal:
```bash
docker compose exec armod-core bash
colcon build --symlink-install
source install/setup.bash
ros2 launch armod_bringup bringup.launch.py
```

To run headless (without the animated eyes display):
```bash
ros2 launch armod_bringup bringup.launch.py launch_face:=false
```

Or launch only the face display node:
```bash
ros2 launch armod_bringup face.launch.py
```

#### Face Display Controls
- `X` / `Y` — toggle horizontal / vertical tracking axis flip live (horizontal is flipped by default so the eyes follow you naturally).
- `D` — toggle the corner debug overlay (telemetry + live camera preview with tracked face box; only subscribes to `/camera/image_raw` while enabled).
- `Q`, `ESC`, or tap the **top-right corner** of the touchscreen — exit the display cleanly.

### 6. Verify
In another container shell:
```bash
docker compose exec armod-core bash
ros2 topic list
ros2 topic hz /camera/image_raw
ros2 topic echo /vision/face_position
ls -l /dev/ttyAMA0
```

### 7. Stop
```bash
docker compose down
```
