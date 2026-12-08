import subprocess
import sys
from pathlib import Path

import pytest

from deepclip_mcp import guards
from deepclip_mcp.guards import MediaRejected, sniff_kind, validate_media, validate_num_frames

PNG = b"\x89PNG\r\n\x1a\n" + b"\0" * 32
MP4 = b"\0\0\0\x18ftypisom" + b"\0" * 32


def write(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


@pytest.mark.parametrize(
    "data,kind",
    [
        (b"\x89PNG\r\n\x1a\n" + b"\0" * 8, "image"),
        (b"\xff\xd8\xff\xe0" + b"\0" * 8, "image"),
        (b"GIF89a" + b"\0" * 8, "image"),
        (b"RIFF\0\0\0\0WEBP" + b"\0" * 8, "image"),
        (b"BM" + b"\0" * 16, "image"),
        (b"\0\0\0\x18ftypisom" + b"\0" * 8, "video"),
        (b"\x1a\x45\xdf\xa3" + b"\0" * 8, "video"),
        (b"RIFF\0\0\0\0AVI " + b"\0" * 8, "video"),
        (b"just some plain text here", None),
        (b"<html><body>hi</body></html>", None),
    ],
)
def test_sniff_kind_signatures(tmp_path, data, kind):
    assert sniff_kind(write(tmp_path, "f.bin", data)) == kind


def test_text_file_named_jpg_rejected(tmp_path):
    with pytest.raises(MediaRejected):
        validate_media(write(tmp_path, "a.jpg", b"hello world, not an image"), "image")


def test_html_page_rejected(tmp_path):
    with pytest.raises(MediaRejected):
        validate_media(write(tmp_path, "a.png", b"<html><body>login</body></html>"), "image")


def test_image_given_to_video_kind_rejected(tmp_path):
    with pytest.raises(MediaRejected):
        validate_media(write(tmp_path, "a.png", PNG), "video")


def test_video_given_to_image_kind_rejected(tmp_path):
    with pytest.raises(MediaRejected):
        validate_media(write(tmp_path, "a.mp4", MP4), "image")


def test_image_over_10mb_rejected(tmp_path):
    p = write(tmp_path, "a.png", PNG + b"\0" * (10 * 1024 * 1024))
    with pytest.raises(MediaRejected) as e:
        validate_media(p, "image")
    assert str(tmp_path) not in str(e.value)


def test_video_over_50mb_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "video_duration_seconds", lambda p: 1.0)
    p = write(tmp_path, "a.mp4", MP4 + b"\0" * (50 * 1024 * 1024))
    with pytest.raises(MediaRejected):
        validate_media(p, "video")


def test_video_over_120s_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "video_duration_seconds", lambda p: 121.0)
    with pytest.raises(MediaRejected, match="120"):
        validate_media(write(tmp_path, "a.mp4", MP4), "video")


def test_video_at_120s_accepted(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "video_duration_seconds", lambda p: 120.0)
    validate_media(write(tmp_path, "a.mp4", MP4), "video")


def test_unreadable_video_duration_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "video_duration_seconds", lambda p: None)
    with pytest.raises(MediaRejected, match="could not be read") as e:
        validate_media(write(tmp_path, "a.mp4", MP4), "video")
    assert str(tmp_path) not in str(e.value)


def test_num_frames_bounds():
    with pytest.raises(MediaRejected):
        validate_num_frames(0)
    validate_num_frames(1)
    validate_num_frames(40)
    with pytest.raises(MediaRejected):
        validate_num_frames(41)


def test_guards_and_checks_do_not_import_mcp():
    code = (
        "import sys, deepclip_mcp.guards, deepclip_mcp.checks; "
        "assert 'mcp' not in sys.modules, 'mcp imported'"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, cwd=Path(__file__).resolve().parent.parent)
    assert r.returncode == 0, r.stderr
