"""
video_utils.py — Frame extraction utilities for CaptionCrafters.

Extracts evenly-spaced keyframes from a video file and returns them
as base64-encoded JPEG strings (ready for the Fireworks Vision API).
"""

import cv2
import base64
import os
from io import BytesIO
from PIL import Image


def extract_keyframes(video_path: str, num_frames: int = 3) -> list[str]:
    """
    Extract evenly spaced keyframes from a video file.

    Args:
        video_path: Absolute or relative path to the video file.
        num_frames: Number of frames to extract (default 3).

    Returns:
        A list of base64-encoded JPEG image strings.
        Returns an empty list if the video cannot be opened.
    """
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file not found: {video_path}")

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video file: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if total_frames == 0:
        cap.release()
        return []

    # Ensure we don't request more frames than exist
    num_frames = min(num_frames, total_frames)

    # Calculate evenly spaced frame indices (skip very first/last to avoid black frames)
    step = total_frames // (num_frames + 1)
    frame_indices = [step * (i + 1) for i in range(num_frames)]

    b64_frames = []
    for idx in frame_indices:
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = cap.read()
        if not ret:
            continue

        # Convert BGR (OpenCV default) to RGB
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)

        # Resize to max 1024px on longest side to save tokens (images are expensive)
        h, w = frame_rgb.shape[:2]
        max_dim = 1024
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            new_w, new_h = int(w * scale), int(h * scale)
            frame_rgb = cv2.resize(frame_rgb, (new_w, new_h), interpolation=cv2.INTER_AREA)

        # Encode to JPEG and then base64
        pil_img = Image.fromarray(frame_rgb)
        buffer = BytesIO()
        pil_img.save(buffer, format="JPEG", quality=85)
        b64_str = base64.b64encode(buffer.getvalue()).decode("utf-8")
        b64_frames.append(b64_str)

    cap.release()
    return b64_frames


def get_video_metadata(video_path: str) -> dict:
    """
    Returns basic metadata about a video file.

    Args:
        video_path: Path to the video file.

    Returns:
        Dict with fps, frame_count, duration_seconds, width, height.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        return {}

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    duration = frame_count / fps if fps > 0 else 0

    cap.release()

    return {
        "fps": round(fps, 2),
        "frame_count": frame_count,
        "duration_seconds": round(duration, 2),
        "width": width,
        "height": height,
    }
