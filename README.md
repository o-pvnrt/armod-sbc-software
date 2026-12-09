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

### 4. Open a Shell Inside the Container
```bash
docker compose exec armod-core bash
ros2 topic list
ls -l /dev/ttyAMA0
```

### 5. Stop
```bash
docker compose down
```
