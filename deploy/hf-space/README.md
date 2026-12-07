---
title: DeepClip MCP
emoji: 🎬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.19.0
app_file: app.py
license: mit
short_description: Remote MCP server that checks images and videos for deepfakes
---

# DeepClip MCP

A remote [MCP](https://modelcontextprotocol.io) server for [DeepClip](https://github.com/KoreaPeter/DeepClip), a face forgery (deepfake) detector. Connect an MCP client to the endpoint and let your assistant check a photo or a video.

## Endpoint

```
https://koreapeter-deepclip-mcp.hf.space/gradio_api/mcp/
```

## Tools

- `detect_image_forgery(file, mode)`: checks the face in an image. Returns `face_found`, `prob` (how likely the face is fake), per-region `artifacts` and the `model` used.
- `detect_video_forgery(file, mode, num_frames, agg_mode)`: samples frames evenly across a video, checks the face in each and combines them into one result.

Parameters:

- `mode`: `fast` (default, DeepClip-B0) or `pro` (DeepClip-B5, slower, more accurate).
- `num_frames`: frames to sample from a video, 1 to 40 (default 20).
- `agg_mode`: how frame probabilities are combined: `conf` (default), `mean` or `vote`.

## Input

Pass a public `http://` or `https://` URL as `file`. Local paths are not accepted. In the web UI you can upload a file instead.

## Limits

- Images: up to 10 MB. Videos: up to 50 MB and 120 seconds.
- Requests are processed one at a time on shared CPU hardware, so the first call after a cold start can be slow.

## Notes

Results are a statistical estimate, not proof. They can be wrong, so do not use them as the only basis for a decision about a person. This Space is for research and education.
