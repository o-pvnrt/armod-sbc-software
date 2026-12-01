"""Utilities for ensuring the OpenCV Zoo YuNet ONNX model is available locally."""

from __future__ import annotations

import os
import urllib.error
import urllib.request
from pathlib import Path

YUNET_MODEL_FILENAME = "face_detection_yunet_2023mar.onnx"
YUNET_MODEL_URL = (
    "https://github.com/opencv/opencv_zoo/raw/main/models/"
    "face_detection_yunet/face_detection_yunet_2023mar.onnx"
)
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent / "models" / YUNET_MODEL_FILENAME
MIN_EXPECTED_BYTES = 100_000  # Official model is ~233 KB


def ensure_yunet_model(
    model_path: Path | str = DEFAULT_MODEL_PATH,
    url: str = YUNET_MODEL_URL,
    timeout: float = 30.0,
) -> Path:
    """Return path to the YuNet ONNX model, downloading it automatically if missing."""
    target = Path(model_path).expanduser().resolve()
    if target.is_file() and target.stat().st_size >= MIN_EXPECTED_BYTES:
        return target

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_suffix(target.suffix + ".tmp")

    print(f"[model] Downloading YuNet model to {target} ...")
    try:
        req = urllib.request.Request(
            url,
            headers={"User-Agent": "armod-eyes-demo/1.0"},
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp, open(
            tmp_path, "wb"
        ) as out:
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                out.write(chunk)

        size = tmp_path.stat().st_size
        if size < MIN_EXPECTED_BYTES:
            raise RuntimeError(
                f"Downloaded model is unexpectedly small ({size} bytes)."
            )

        os.replace(tmp_path, target)
        print(f"[model] Downloaded YuNet model ({size:,} bytes).")
        return target
    except (urllib.error.URLError, OSError, RuntimeError) as exc:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise RuntimeError(
            f"Failed to download YuNet model from {url} to {target}: {exc}"
        ) from exc
