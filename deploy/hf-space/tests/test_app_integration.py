"""The combined Space app: the original demo plus the MCP tools. transformers is stubbed (no torch needed)."""

import importlib.util
import sys
import types
from pathlib import Path

import pytest

APP_PATH = Path(__file__).resolve().parents[1] / "app.py"


@pytest.fixture(scope="module")
def combined():
    saved = {k: sys.modules.get(k) for k in ("transformers", "deepclip.data.text.template")}
    tf = types.ModuleType("transformers")
    tf.pipeline = lambda *a, **k: (_ for _ in ()).throw(AssertionError("pipeline must not load on import"))
    sys.modules["transformers"] = tf
    tpl = types.ModuleType("deepclip.data.text.template")
    tpl.REAL_TEXT = "real"
    tpl.REGION_PHRASES = {}
    tpl.REGIONS = []
    tpl.TYPE_PHRASES = {}
    tpl.TYPES = []
    sys.modules["deepclip.data.text.template"] = tpl
    import mcp_tools

    mcp_tools._preload_thread = None
    spec = importlib.util.spec_from_file_location("space_app_under_test", APP_PATH)
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
        yield mod
    finally:
        for k, v in saved.items():
            if v is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = v


def test_demo_is_built_with_delete_cache(combined):
    assert combined.demo is not None
    assert combined.demo.delete_cache == (60, 300)


def test_import_does_not_start_preload_or_launch(combined):
    import mcp_tools

    assert mcp_tools._preload_thread is None
    assert not combined.demo.is_running


def test_main_block_starts_preload_then_launches(combined, monkeypatch):
    import gradio as gr

    import mcp_tools

    calls = []
    monkeypatch.setattr(mcp_tools, "start_preload", lambda: calls.append("preload"))
    monkeypatch.setattr(combined, "start_preload", lambda: calls.append("preload"))
    monkeypatch.setattr(gr.Blocks, "launch", lambda self, **kw: calls.append(("launch", kw)))
    src = APP_PATH.read_text(encoding="utf-8")
    main_src = src[src.index('if __name__ == "__main__":'):]
    exec(compile(main_src, str(APP_PATH), "exec"), {**vars(combined), "__name__": "__main__"})
    assert calls[0] == "preload"
    kind, kw = calls[1]
    assert kind == "launch" and kw["mcp_server"] is True


def test_mcp_tools_are_exactly_the_two_and_analyze_stays_callable(combined):
    from test_mcp_tools import run_probe

    out = run_probe("combined")
    assert set(out["tools"]) == {"detect_image_forgery", "detect_video_forgery"}
    # the original event keeps its public name and stays reachable over the HTTP API
    assert len([d for d in combined.demo.config["dependencies"] if d.get("api_name") == "analyze"]) == 1
    assert out["analyze_status"] == 200 and out["analyze_has_event_id"]


def test_api_info_lists_the_mcp_endpoints(combined):
    info = combined.demo.get_api_info()["named_endpoints"]
    assert "/detect_image_forgery" in info and "/detect_video_forgery" in info
    # "analyze" is "undocumented" (hidden from MCP), so it is callable but not listed in the API docs
    assert "/analyze" not in info


def test_heavy_events_share_one_concurrency_group(combined):
    heavy = {"predict", "detect_image_forgery", "detect_video_forgery"}
    fns = [f for f in combined.demo.fns.values() if f.name in heavy]
    assert {f.name for f in fns} == heavy
    for f in fns:
        assert f.concurrency_id == "deepclip", f.name
        assert f.concurrency_limit == 1, f.name
