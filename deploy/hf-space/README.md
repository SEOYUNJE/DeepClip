---
title: DeepClip
emoji: 💻
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.19.0
python_version: '3.13'
app_file: app.py
pinned: false
license: mit
short_description: Region-Aware Face Forgery Artifact Description with CLIP
---

# DeepClip

Face forgery (deepfake) analysis with [DeepClip](https://github.com/SEOYUNJE/DeepClip). Upload an image or a video in the demo above.

## Remote MCP server

This Space also serves two [MCP](https://modelcontextprotocol.io) tools, so an assistant can check a photo or a video for you.

Endpoint (streamable HTTP):

```
https://koreapeter-deepclip.hf.space/gradio_api/mcp/
```

Tools:

- `detect_image_forgery(file, mode)`: checks the face in an image. Returns `face_found`, `prob` (how likely the face is fake), per-region `artifacts` and the `model` used.
- `detect_video_forgery(file, mode, num_frames, agg_mode)`: samples frames evenly across a video, checks the face in each and combines them into one result.

Parameters: `file` is a public `http://` or `https://` URL (local paths are not accepted); `mode` is `fast` (default) or `pro` (slower, more accurate); `num_frames` is 1 to 40 (default 20); `agg_mode` is `conf` (default), `mean` or `vote`.

Limits: images up to 10 MB; videos up to 50 MB and 120 seconds. Requests run one at a time on shared CPU hardware, so the first call after a cold start can be slow.

Results are a statistical estimate, not proof. They can be wrong, so do not use them as the only basis for a decision about a person. This Space is for non-commercial research and education only, under the FaceForensics++ terms.

Configuration reference: https://huggingface.co/docs/hub/spaces-config-reference
