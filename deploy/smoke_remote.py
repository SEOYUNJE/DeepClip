"""Smoke test for the remote DeepClip MCP server (the Hugging Face Space).

    python deploy/smoke_remote.py https://koreapeter-deepclip.hf.space/gradio_api/mcp/ \
        --image-url https://example.com/face.jpg --video-url https://example.com/clip.mp4 \
        [--image-file face.jpg --video-file clip.mp4] [--timeout 300]

Lists the tools, then calls both tools in fast and pro mode with the public URLs and checks the results.
Exit code 1 if the tool list or any URL call fails. The optional --image-file/--video-file part tries Gradio's
upload flow and only prints an INFO line (Gradio's MCP layer is known to accept http(s) URLs only).
Needs the `mcp` package (1.x or 2.x) and nothing else beyond the standard library.
"""

import argparse
import ast
import asyncio
import json
import mimetypes
import sys
import time
import urllib.request
import uuid
from contextlib import asynccontextmanager

try:  # mcp 2.x
    from mcp.client import ClientSession
    from mcp.client.streamable_http import streamable_http_client as _http_client

    _API = 2
except ImportError:  # mcp 1.x
    from mcp import ClientSession
    from mcp.client.streamable_http import streamablehttp_client as _http_client

    _API = 1

TOOLS = {"detect_image_forgery", "detect_video_forgery"}
MODELS = {"fast": "deepclip_b0_v2_ap", "pro": "deepclip_b5_v2_ap"}
KEYS = {"face_found", "prob", "artifacts", "model"}


@asynccontextmanager
async def open_session(url: str):
    """Yield an initialized ClientSession for either client API."""
    async with _http_client(url) as streams:
        read, write = streams[0], streams[1]  # 1.x also yields a third item
        async with ClientSession(read, write) as session:
            await session.initialize()
            yield session


def result_dict(res) -> dict:
    """Pull the result dict out of a CallToolResult (structured content first, then the text)."""
    is_error = getattr(
        res, "is_error", getattr(res, "isError", False)
    )  # 2.x / 1.x spelling
    texts = [getattr(c, "text", str(c)) for c in res.content]
    if is_error:
        raise RuntimeError("tool error: " + " ".join(texts)[:300])
    data = getattr(res, "structured_content", None) or getattr(
        res, "structuredContent", None
    )
    if not data:
        text = "".join(texts)
        try:
            data = json.loads(text)
        except ValueError:  # Gradio may send the Python repr of the dict
            data = ast.literal_eval(text)
    if set(data) == {"result"} and isinstance(data["result"], dict):  # wrapped output
        data = data["result"]
    return data


async def call(session, tool: str, args: dict, timeout: float) -> dict:
    res = await asyncio.wait_for(session.call_tool(tool, args), timeout)
    return result_dict(res)


def upload(base: str, path: str) -> str:
    """POST a local file to Gradio's /gradio_api/upload and return the server-side path."""
    boundary = uuid.uuid4().hex
    name = path.replace("\\", "/").rsplit("/", 1)[-1]
    ctype = mimetypes.guess_type(name)[0] or "application/octet-stream"
    with open(path, "rb") as f:
        content = f.read()
    body = (
        (
            f'--{boundary}\r\nContent-Disposition: form-data; name="files"; filename="{name}"\r\n'
            f"Content-Type: {ctype}\r\n\r\n"
        ).encode()
        + content
        + f"\r\n--{boundary}--\r\n".encode()
    )
    req = urllib.request.Request(
        base + "/gradio_api/upload",
        data=body,
        headers={"Content-Type": f"multipart/form-data; boundary={boundary}"},
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        return json.loads(resp.read())[0]


async def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument(
        "mcp_url",
        help="MCP endpoint, e.g. https://koreapeter-deepclip.hf.space/gradio_api/mcp/",
    )
    ap.add_argument(
        "--image-url", required=True, help="public http(s) URL of a face image"
    )
    ap.add_argument(
        "--video-url",
        required=True,
        help="public http(s) URL of a short video with a face",
    )
    ap.add_argument(
        "--image-file", help="local image, for the informational upload check"
    )
    ap.add_argument(
        "--video-file", help="local video, for the informational upload check"
    )
    ap.add_argument(
        "--timeout", type=float, default=300, help="seconds per call (default 300)"
    )
    args = ap.parse_args()

    failures = 0
    print(f"mcp client API: {_API}.x")
    async with open_session(args.mcp_url) as session:
        names = {t.name for t in (await session.list_tools()).tools}
        # On a Space, Gradio prefixes tool names with the Space name, e.g. DeepClip_detect_image_forgery.
        actual = {t: n for t in TOOLS for n in names if n == t or n.endswith("_" + t)}
        if len(names) != len(TOOLS) or set(actual) != TOOLS:
            print(f"FAIL tools: expected {sorted(TOOLS)}, got {sorted(names)}")
            return 1
        print(f"OK   tools: {sorted(names)}")

        jobs = [
            ("detect_image_forgery", {"file": args.image_url}),
            ("detect_video_forgery", {"file": args.video_url, "num_frames": 8}),
        ]
        for mode in ("fast", "pro"):
            for tool, extra in jobs:
                start = time.perf_counter()
                try:
                    out = await call(
                        session, actual[tool], {**extra, "mode": mode}, args.timeout
                    )
                    secs = time.perf_counter() - start
                    missing = KEYS - set(out)
                    if missing:
                        raise ValueError(f"missing keys {sorted(missing)}")
                    if out["model"] != MODELS[mode]:
                        raise ValueError(
                            f"model {out['model']!r}, expected {MODELS[mode]!r}"
                        )
                    print(
                        f"OK   {mode:4} {tool:21} {secs:6.1f}s prob={out['prob']} "
                        f"face_found={out['face_found']} model={out['model']}"
                    )
                except Exception as e:  # noqa: BLE001 - report every combination
                    failures += 1
                    secs = time.perf_counter() - start
                    why = repr(e)
                    if isinstance(e, TimeoutError):
                        why += f" (timed out after {args.timeout:g}s)"
                    print(f"FAIL {mode:4} {tool:21} {secs:6.1f}s {why}")

        # Informational: Gradio's MCP layer is known to reject uploaded server paths (URL-only validation).
        base = args.mcp_url.split("/gradio_api/")[0].rstrip("/")
        for tool, path, extra in (
            ("detect_image_forgery", args.image_file, {}),
            ("detect_video_forgery", args.video_file, {"num_frames": 8}),
        ):
            if not path:
                continue
            try:
                server_path = await asyncio.to_thread(upload, base, path)
                out = await call(
                    session,
                    actual[tool],
                    {"file": server_path, "mode": "fast", **extra},
                    args.timeout,
                )
                print(f"INFO upload {tool}: accepted, prob={out.get('prob')}")
            except Exception as e:  # noqa: BLE001
                print(f"INFO upload {tool}: not accepted ({repr(e)[:150]})")

    print(
        "FAILED" if failures else "PASSED", f"({failures} failing)" if failures else ""
    )
    return 1 if failures else 0


if __name__ == "__main__":
    try:
        sys.exit(asyncio.run(main()))
    except Exception as e:  # noqa: BLE001 - e.g. the endpoint cannot be reached
        print(f"FAIL cannot talk to the server: {e!r}")
        sys.exit(1)
