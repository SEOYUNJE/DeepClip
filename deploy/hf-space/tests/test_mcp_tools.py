import json
import os
import subprocess
import sys
from pathlib import Path

import gradio as gr
import pytest

import mcp_tools
from deepclip_mcp import guards, predictors
from deepclip_mcp.schemas import ForgeryResult

PROBE = Path(__file__).resolve().parent / "_probe.py"


def run_probe(kind):
    """Launch the MCP server in a fresh process (Gradio lists no tools on a second launch in one process)."""
    p = subprocess.run(
        [sys.executable, str(PROBE), kind], capture_output=True, text=True, timeout=120, encoding="utf-8",
        env={**os.environ, "PYTHONIOENCODING": "utf-8", "PYTHONUTF8": "1"},
    )
    lines = [ln for ln in p.stdout.splitlines() if ln.startswith("PROBE:")]
    assert lines, p.stdout + p.stderr
    return json.loads(lines[-1][len("PROBE:"):])


OK = {"prob": 0.9, "artifacts": {"face": {"blur": 0.1}}}
PNG = b"\x89PNG\r\n\x1a\n" + b"\x00" * 64
MP4 = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 64


class FakePredictor:
    def __init__(self):
        self.result = dict(OK)
        self.calls = []

    def predict_img_artifacts(self, *args):
        self.calls.append(args)
        return dict(self.result)

    def predict_video_artifacts(self, *args):
        self.calls.append(args)
        return dict(self.result)


@pytest.fixture
def fake(monkeypatch):
    f = FakePredictor()
    monkeypatch.setattr(predictors, "image_predictor", lambda name: f)
    monkeypatch.setattr(predictors, "video_predictor", lambda name: f)
    return f


def _write(tmp_path, name, data):
    p = tmp_path / name
    p.write_bytes(data)
    return str(p)


def test_image_returns_forgery_result_dict(fake, tmp_path):
    out = mcp_tools.detect_image_forgery(_write(tmp_path, "a.png", PNG))
    expected = ForgeryResult(
        face_found=True, prob=0.9, artifacts={"face": {"blur": 0.1}}, model="deepclip_b0_v2_ap"
    ).model_dump()
    assert out == expected


def test_pro_mode_returns_b5_model(fake, tmp_path):
    out = mcp_tools.detect_image_forgery(_write(tmp_path, "a.png", PNG), mode="pro")
    assert out["model"] == "deepclip_b5_v2_ap"


def test_no_face_returns_not_found_not_error(fake, tmp_path):
    fake.result = {"prob": 0.5, "artifacts": None}
    out = mcp_tools.detect_image_forgery(_write(tmp_path, "a.png", PNG))
    assert out["face_found"] is False
    assert out["prob"] == 0.5


def test_text_file_raises_gradio_error(fake, tmp_path):
    with pytest.raises(gr.Error):
        mcp_tools.detect_image_forgery(_write(tmp_path, "a.txt", b"hello world"))
    assert fake.calls == []


def test_video_tool_rejects_image_file(fake, tmp_path):
    with pytest.raises(gr.Error):
        mcp_tools.detect_video_forgery(_write(tmp_path, "a.png", PNG))
    assert fake.calls == []


def test_image_tool_rejects_video_file(fake, tmp_path):
    with pytest.raises(gr.Error):
        mcp_tools.detect_image_forgery(_write(tmp_path, "a.mp4", MP4))
    assert fake.calls == []


def test_num_frames_41_raises_gradio_error(fake, tmp_path):
    with pytest.raises(gr.Error):
        mcp_tools.detect_video_forgery(_write(tmp_path, "a.mp4", MP4), num_frames=41)
    assert fake.calls == []


def test_importing_app_does_not_start_preload():
    assert mcp_tools._preload_thread is None


def test_video_happy_path_goes_through_run_video_check(fake, tmp_path, monkeypatch):
    seen = {}

    def fake_check(path, mode, num_frames, agg_mode):
        seen["args"] = (path, mode, num_frames, agg_mode)
        return ForgeryResult(face_found=True, prob=0.7, artifacts={"face": {"blur": 0.2}}, model="m")

    monkeypatch.setattr(mcp_tools, "run_video_check", fake_check)
    monkeypatch.setattr(guards, "video_duration_seconds", lambda path: 5.0)  # no cv2 needed
    path = _write(tmp_path, "a.mp4", MP4)
    out = mcp_tools.detect_video_forgery(path, "pro", 12, "mean")
    assert seen["args"] == (path, "pro", 12, "mean")
    assert out == {"face_found": True, "prob": 0.7, "artifacts": {"face": {"blur": 0.2}}, "model": "m"}


def test_preload_failure_is_logged_not_swallowed(monkeypatch, capsys):
    def boom(name):
        raise RuntimeError("no weights")

    monkeypatch.setattr(predictors, "image_predictor", boom)
    monkeypatch.setattr(mcp_tools, "_preload_thread", None)
    mcp_tools.start_preload().join(10)
    err = capsys.readouterr().err
    assert "preloading" in err and "no weights" in err
    monkeypatch.setattr(mcp_tools, "_preload_thread", None)


def test_mcp_tool_names_and_params():
    out = run_probe("standalone")["tools"]
    assert set(out) == {"detect_image_forgery", "detect_video_forgery"}
    img = out["detect_image_forgery"]["properties"]
    vid = out["detect_video_forgery"]["properties"]
    assert set(img) == {"file", "mode"}
    assert set(vid) == {"file", "mode", "num_frames", "agg_mode"}
    assert img["mode"]["enum"] == ["fast", "pro"]
    assert vid["agg_mode"]["enum"] == ["conf", "mean", "vote"]
    assert "not proof" in out["detect_image_forgery"]["description"]
    assert vid["num_frames"]["type"] == "integer"


def test_fractional_num_frames_is_rejected(fake, tmp_path):
    with pytest.raises(gr.Error, match="whole number"):
        mcp_tools.detect_video_forgery(_write(tmp_path, "a.mp4", MP4), num_frames=20.5)
    assert fake.calls == []


def test_float_whole_num_frames_reaches_predictor_as_int(fake, tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "video_duration_seconds", lambda path: 5.0)
    mcp_tools.detect_video_forgery(_write(tmp_path, "a.mp4", MP4), num_frames=20.0)
    assert fake.calls
    n = fake.calls[0][1]
    assert n == 20 and type(n) is int


def test_ensure_predictor_builds_once_under_concurrency(monkeypatch):
    import threading
    import time

    count = []

    def factory(name):
        count.append(name)
        time.sleep(0.2)
        return object()

    cache = {}

    def cached(name):  # like lru_cache without its own locking
        if name not in cache:
            cache[name] = factory(name)
        return cache[name]

    monkeypatch.setattr(predictors, "image_predictor", cached)
    ts = [threading.Thread(target=mcp_tools._ensure_predictor, args=("image", "m")) for _ in range(2)]
    [t.start() for t in ts]
    [t.join(10) for t in ts]
    assert count == ["m"]
