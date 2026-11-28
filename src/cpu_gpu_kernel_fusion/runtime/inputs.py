"""Decode real image and video inputs as grayscale uint8 frames."""

from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np


def decode_image(data):
    if not data:
        raise ValueError("Image is empty")
    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if image is None:
        raise ValueError("Image could not be decoded")
    return image


def video_frames(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError("Video could not be opened")
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    finally:
        capture.release()


def uploaded_video_frames(data):
    with TemporaryDirectory() as directory:
        path = Path(directory) / "upload"
        path.write_bytes(data)
        yield from video_frames(path)


def load_frames(path, *, video=False):
    if video:
        yield from video_frames(path)
    elif path.is_dir():
        for image in sorted(path.iterdir()):
            if image.is_file() and image.suffix.lower() in {
                ".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".webp"
            }:
                yield decode_image(image.read_bytes())
    else:
        yield decode_image(path.read_bytes())
