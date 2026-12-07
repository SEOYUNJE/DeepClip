# Gradio MCP spike notes (2026-12-08)

Local-only results. Environment: Windows 10, Python 3.13.5, fresh venv, `gradio[mcp]==6.19.0`
(gradio 6.19.0, gradio_client 2.5.0, **mcp 1.30.0**, pydantic 2.12.5). Test app: two fake functions
`detect_image_forgery(file, mode)` / `detect_video_forgery(file, mode, num_frames, agg_mode)`, wrapped per
component (`gr.File`, `gr.Image(type="filepath")`, `gr.Video`), launched with `demo.launch(mcp_server=True)`.
Client: the `mcp` 1.30.0 SDK (`streamablehttp_client`). Remote (HF Space) checks are at the bottom.

## Summary table

| # | Question | Result |
|---|----------|--------|
| 1 | Endpoint (streamable HTTP) | `http://<host>/gradio_api/mcp/` (trailing slash; initialize reports server name `Gradio`, protocol `2025-11-25`). Legacy SSE at `/gradio_api/mcp/sse` also answers 200. Schema JSON at `/gradio_api/mcp/schema`. `/mcp` is 404. For `server.json`: `https://<owner>-<space>.hf.space/gradio_api/mcp/` (host form to be confirmed remotely). |
| 2 | Tool name | Function name verbatim (`file_image`, `detect_image_forgery`, ...), no prefix locally. `api_name` is ignored for the MCP tool name. Two events using the same function get `name`, `name_1`: avoid reusing one function across components. Space-name prefix: PENDING (remote). |
| 3 | Public URL string as file input | YES for `gr.File`, `gr.Image(type="filepath")` and `gr.Video`. Gradio downloads the URL server-side and the function receives a temp-file path (File gives a `NamedString`, Image/Video give a `str`). See the table below. |
| 4 | `mode` / `num_frames` in schema | `Literal[...]` and `gr.Radio` both become `{"enum": [...], "type": "string", "default": ...}`. `gr.Slider(8, 40)` or `int` becomes `{"type": "number", "default": 16}` with NO min/max in the schema; Gradio still enforces the Slider bounds at call time (`Value 99 is greater than maximum value 40.`) and enum values (`Input validation error: 'bogus' is not one of ['fast', 'accurate']`). Put the range in the docstring `Args:`; that text becomes the per-parameter `description`. |
| 5 | Upload flow / mcp version | `POST /gradio_api/upload` (multipart `files=@x`) returns `["<server temp path>"]`. That bare path is REJECTED by the MCP tool (`Invalid file data format, provide a url ('http://...' or 'https://...')`). Only http(s) URLs are accepted. `gradio[mcp]` installs `mcp` **1.30.0**; the extra pins `mcp<2.0.0,>=1.21.0`. |

## Tool schemas (mcp 1.30.0 client, local)

`gr.File` tools (`file_image`, `file_video`) and `gr.Video` (`video_video`); video variant shown:

```json
{"type": "object", "properties": {
  "file": {"required": ["path"], "title": "FileData", "type": "string",
           "description": "video", "format": "Gradio File Input - a http or https url to a file"},
  "mode": {"enum": ["fast", "accurate"], "title": "Radio", "type": "string", "description": "mode", "default": "fast"},
  "num_frames": {"type": "number", "description": "frames", "default": 16},
  "agg_mode": {"enum": ["mean", "max"], "title": "Radio", "type": "string", "description": "agg", "default": "mean"}}}
```

`gr.Image` differs only in the `file` property: `{"title": "ImageData", "type": "string", "format": "Gradio File Input - a http or https url to a file"}` (no `required: ["path"]`).

Every tool description gets this sentence appended: "If a user passes a file as an input, use the upload_file_to_gradio tool, if present, to upload the file to the gradio app and create a Gradio File Input. Then use the returned path as the input to the tool". No `upload_file_to_gradio` tool is listed locally (the tool list contains only our functions).

## Results per input type (local)

| Component | Public URL string | Uploaded server path (bare) | URL pointing at local `/gradio_api/file=...` |
|-----------|-------------------|------------------------------|-----------------------------------------------|
| `gr.File` (image and video) | OK, function got the temp path of the downloaded file | rejected: not http(s) | rejected: `Hostname 127.0.0.1 failed validation` (SSRF guard blocks localhost) |
| `gr.Image(type="filepath")` | OK | rejected | rejected (same) |
| `gr.Video` | OK | rejected | rejected (same) |

All three components behave the same for public URLs. A raw local path (`C:/Windows/win.ini`, `/etc/passwd`) is also rejected, so there is no arbitrary local-file read through MCP.

Sample public URL results:
- `https://www.python.org/static/img/python-logo.png`: works for `gr.File` and `gr.Image`.
- `https://samplelib.com/lib/preview/mp4/sample-5s.mp4`: works for `gr.File` and `gr.Video`.
- The suggested `.../thumb/4/47/PNG_transparency_demonstration_1.png/280px-...png` URL returns HTTP 400 even with curl; the full-size `https://upload.wikimedia.org/wikipedia/commons/4/47/PNG_transparency_demonstration_1.png` returns 403 to Gradio's downloader (Wikimedia blocks bot clients), surfaced only as the generic "The upstream Gradio app has raised an exception but has not enabled verbose error reporting. To enable, set show_error=True in launch()". Set `show_error=True` to see real errors; avoid Wikimedia in tests.

## Observations affecting design

- URL input works, so a Gradio Space is viable; no need to fall back to design C (FastAPI + official MCP SDK).
- A client holding only a local file cannot call the remote tool by path. It must host the file at a public URL, or use the `upload_file_to_gradio` helper that Gradio's remote flow mentions (not present in a plain local streamable-HTTP tool list; check remotely).
- Slider min/max are not in the JSON schema: state "8 to 40" in the docstring `Args:`.
- Give each exposed tool a unique function name (reuse yields `_1` suffixes).
- `File` input arrives as `NamedString` (str subclass), `Image(type="filepath")`/`Video` as plain `str`.

## mcp version compatibility

- `pip show mcp` in the `gradio[mcp]==6.19.0` venv: **1.30.0**.
- gradio 6.19.0 metadata: `Requires-Dist: mcp<2.0.0,>=1.21.0; extra == 'mcp'`.
- `pip install --dry-run "mcp>=2.0.0,<3.0.0" "gradio[mcp]==6.19.0"` **fails** (`ResolutionImpossible`). `pip install --dry-run "mcp>=2.0.0,<3.0.0"` alone would succeed (mcp 2.3.0, mcp-types, httpx2, httpcore2, truststore) but violates the gradio extra's pin. Conclusion: the Space app (`gradio[mcp]`) and `deepclip[mcp]` with mcp>=2 cannot share one environment.

## Remote (HF Space) checks: PENDING

To verify after the controller creates `KoreaPeter/deepclip-mcp` (not done in this spike):
1. Endpoint URL on the Space: confirm `https://koreapeter-deepclip-mcp.hf.space/gradio_api/mcp/` (host form) for `server.json`, and the SSE path.
2. Tool names on the Space: confirm whether any Space-name prefix is added (locally none) and whether `upload_file_to_gradio` appears in `tools/list` remotely.
3. Public URL string for `gr.File`/`gr.Image`/`gr.Video` on the Space (same table as above), and whether the upload flow (`/gradio_api/upload`, then the returned path/URL) works remotely.
