"""Launch a demo with the MCP server in a fresh process and print what an MCP client sees as JSON.

Run in a subprocess by the tests: Gradio 6.19 lists no tools for the second MCP launch in one process.
Usage: python _probe.py standalone|combined
"""

import asyncio
import importlib.util
import json
import sys
import types
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

import gradio as gr  # noqa: E402
import httpx  # noqa: E402
from mcp import ClientSession  # noqa: E402
from mcp.client.streamable_http import streamablehttp_client  # noqa: E402


def build(kind: str) -> gr.Blocks:
    import mcp_tools

    if kind == "standalone":
        with gr.Blocks() as demo:
            mcp_tools.register_mcp_tools(demo)
        return demo
    tf = types.ModuleType("transformers")
    tf.pipeline = lambda *a, **k: None
    sys.modules["transformers"] = tf
    tpl = types.ModuleType("deepclip.data.text.template")
    tpl.REAL_TEXT, tpl.REGION_PHRASES, tpl.REGIONS, tpl.TYPE_PHRASES, tpl.TYPES = "real", {}, [], {}, []
    sys.modules["deepclip.data.text.template"] = tpl
    spec = importlib.util.spec_from_file_location("space_app_probe", HERE.parent / "app.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.demo


async def tools(url: str):
    async with streamablehttp_client(url.rstrip("/") + "/gradio_api/mcp/") as (r, w, _):
        async with ClientSession(r, w) as s:
            await s.initialize()
            return (await s.list_tools()).tools


def main(kind: str) -> None:
    demo = build(kind)
    _, url, _ = demo.launch(prevent_thread_lock=True, mcp_server=True, server_name="127.0.0.1", server_port=None)
    try:
        listed = asyncio.run(asyncio.wait_for(tools(url), 30))
        out = {
            "tools": {
                t.name: {"properties": t.inputSchema["properties"], "description": t.description} for t in listed
            }
        }
        if kind == "combined":
            r = httpx.post(url.rstrip("/") + "/gradio_api/call/analyze", json={"data": [None, 8, "conf"]}, timeout=20)
            out["analyze_status"] = r.status_code
            out["analyze_has_event_id"] = "event_id" in r.json()
        sys.stdout.write("PROBE:" + json.dumps(out) + "\n")
    finally:
        demo.close()


if __name__ == "__main__":
    main(sys.argv[1])
