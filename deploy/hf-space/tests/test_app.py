import asyncio

import gradio as gr
import pytest

import app
from deepclip_mcp import predictors
from deepclip_mcp.schemas import ForgeryResult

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
    out = app.detect_image_forgery(_write(tmp_path, "a.png", PNG))
    expected = ForgeryResult(
        face_found=True, prob=0.9, artifacts={"face": {"blur": 0.1}}, model="deepclip_b0_v2_ap"
    ).model_dump()
    assert out == expected


def test_pro_mode_returns_b5_model(fake, tmp_path):
    out = app.detect_image_forgery(_write(tmp_path, "a.png", PNG), mode="pro")
    assert out["model"] == "deepclip_b5_v2_ap"


def test_no_face_returns_not_found_not_error(fake, tmp_path):
    fake.result = {"prob": 0.5, "artifacts": None}
    out = app.detect_image_forgery(_write(tmp_path, "a.png", PNG))
    assert out["face_found"] is False


def test_text_file_raises_gradio_error(fake, tmp_path):
    with pytest.raises(gr.Error):
        app.detect_image_forgery(_write(tmp_path, "a.txt", b"hello world"))
    assert fake.calls == []


def test_video_tool_rejects_image_file(fake, tmp_path):
    with pytest.raises(gr.Error):
        app.detect_video_forgery(_write(tmp_path, "a.png", PNG))
    assert fake.calls == []


def test_image_tool_rejects_video_file(fake, tmp_path):
    with pytest.raises(gr.Error):
        app.detect_image_forgery(_write(tmp_path, "a.mp4", MP4))
    assert fake.calls == []


def test_num_frames_41_raises_gradio_error(fake, tmp_path):
    with pytest.raises(gr.Error):
        app.detect_video_forgery(_write(tmp_path, "a.mp4", MP4), num_frames=41)
    assert fake.calls == []


def test_importing_app_does_not_start_preload():
    assert app._preload_thread is None


def test_mcp_tool_names_and_params():
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client

    demo = app.build_demo()
    _, url, _ = demo.launch(
        prevent_thread_lock=True, mcp_server=True, server_name="127.0.0.1", server_port=None
    )

    async def list_tools():
        async with streamablehttp_client(url.rstrip("/") + "/gradio_api/mcp/") as (r, w, _):
            async with ClientSession(r, w) as s:
                await s.initialize()
                return (await s.list_tools()).tools

    try:
        tools = asyncio.run(list_tools())
    finally:
        demo.close()
    by_name = {t.name: t for t in tools}
    assert set(by_name) == {"detect_image_forgery", "detect_video_forgery"}
    img = by_name["detect_image_forgery"].inputSchema["properties"]
    vid = by_name["detect_video_forgery"].inputSchema["properties"]
    assert set(img) == {"file", "mode"}
    assert set(vid) == {"file", "mode", "num_frames", "agg_mode"}
    assert img["mode"]["enum"] == ["fast", "pro"]
    assert vid["agg_mode"]["enum"] == ["conf", "mean", "vote"]
    assert "not proof" in by_name["detect_image_forgery"].description
