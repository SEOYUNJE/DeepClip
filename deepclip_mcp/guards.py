"""Input checks for media files handed to a DeepClip tool.

Only the standard library is imported at module level (cv2 is imported lazily), never the MCP SDK, so the
Gradio Space app can use this module next to an older `mcp`. Error messages never contain file paths.
"""

import os
from typing import Literal

__all__ = [
    "MAX_IMAGE_BYTES",
    "MAX_NUM_FRAMES",
    "MAX_VIDEO_BYTES",
    "MAX_VIDEO_SECONDS",
    "MediaRejected",
    "sniff_kind",
    "validate_media",
    "validate_num_frames",
    "video_duration_seconds",
]

MAX_IMAGE_BYTES = 10 * 1024 * 1024
MAX_VIDEO_BYTES = 50 * 1024 * 1024
MAX_VIDEO_SECONDS = 120
MAX_NUM_FRAMES = 40


class MediaRejected(ValueError):
    """The file or the parameters are not acceptable; the message is safe to show to the user."""


def sniff_kind(path: str) -> Literal["image", "video"] | None:
    """Tell image from video by the signature in the first bytes (not by the file name)."""
    with open(path, "rb") as f:
        head = f.read(32)
    if head.startswith((b"\x89PNG\r\n\x1a\n", b"\xff\xd8\xff", b"GIF87a", b"GIF89a", b"BM")):
        return "image"
    if head[:4] == b"RIFF" and head[8:12] == b"WEBP":
        return "image"
    if head[4:8] == b"ftyp" or head.startswith(b"\x1a\x45\xdf\xa3"):
        return "video"
    if head[:4] == b"RIFF" and head[8:12] == b"AVI ":
        return "video"
    return None


def video_duration_seconds(path: str) -> float | None:
    """Duration of a video from its frame count and FPS (None when it cannot be read)."""
    import cv2

    cap = cv2.VideoCapture(path)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        frames = cap.get(cv2.CAP_PROP_FRAME_COUNT)
    finally:
        cap.release()
    if not fps or fps <= 0 or not frames or frames <= 0:
        return None
    return float(frames) / float(fps)


def validate_media(path: str, kind: Literal["image", "video"]) -> None:
    """Raise MediaRejected unless `path` is a file of the given kind within the size and length limits."""
    try:
        size = os.path.getsize(path)
        actual = sniff_kind(path)
    except OSError:
        raise MediaRejected("The file could not be read.") from None
    if actual is None:
        raise MediaRejected(f"The file is not a supported {kind} file.")
    if actual != kind:
        raise MediaRejected(f"Expected {'an' if kind == 'image' else 'a'} {kind} file, but got {'an' if actual == 'image' else 'a'} {actual} file.")
    limit = MAX_IMAGE_BYTES if kind == "image" else MAX_VIDEO_BYTES
    if size > limit:
        raise MediaRejected(f"The {kind} is larger than the {limit // (1024 * 1024)} MB limit.")
    if kind == "video":
        duration = video_duration_seconds(path)
        if duration is None:
            raise MediaRejected("The video could not be read.")
        if duration > MAX_VIDEO_SECONDS:
            raise MediaRejected(f"The video is longer than the {MAX_VIDEO_SECONDS} second limit.")


def validate_num_frames(num_frames: int) -> None:
    """Raise MediaRejected unless 1 <= num_frames <= MAX_NUM_FRAMES."""
    if not 1 <= num_frames <= MAX_NUM_FRAMES:
        raise MediaRejected(f"num_frames must be between 1 and {MAX_NUM_FRAMES}.")
