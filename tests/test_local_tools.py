import asyncio

import pytest

pytest.importorskip("mcp.server")

from deepclip_mcp import predictors  # noqa: E402
from deepclip_mcp.schemas import ForgeryResult  # noqa: E402
from deepclip_mcp.server import mcp  # noqa: E402


def _run(coro):
    return asyncio.run(coro)


def _tools():
    return {t.name: t for t in _run(mcp.list_tools())}


def test_local_tools_keep_path_parameters():
    tools = _tools()
    img = tools["detect_image_forgery"].input_schema["properties"]
    vid = tools["detect_video_forgery"].input_schema["properties"]
    assert {"image_path", "mode"} <= set(img)
    assert {"video_path", "mode", "num_frames", "agg_mode"} <= set(vid)


def test_local_image_tool_result_unchanged(monkeypatch):
    class Fake:
        def predict_img_artifacts(self, path):
            return {"prob": 0.9, "artifacts": {"face": {"blur": 0.1}}}

    monkeypatch.setattr(predictors, "image_predictor", lambda name: Fake())
    out = _run(mcp.call_tool("detect_image_forgery", {"image_path": "x"}))
    data = out.structured_content
    assert ForgeryResult(**data) == ForgeryResult(
        face_found=True, prob=0.9, artifacts={"face": {"blur": 0.1}}, model="deepclip_b0_v2_ap"
    )
