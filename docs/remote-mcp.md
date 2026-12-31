# DeepClip Remote MCP Server

Check whether a face in an image or video has been manipulated (deepfake / face forgery), from any MCP client.
Nothing to install and no sign-in.

```
https://koreapeter-deepclip.hf.space/gradio_api/mcp/
```

Transport: streamable HTTP. Authentication: none.

## Connect

- **Claude (web or desktop):** Settings → Connectors → Add custom connector, then paste the URL above. Leave the OAuth
  fields empty.
- **Claude Code:** `claude mcp add --transport http deepclip-remote https://koreapeter-deepclip.hf.space/gradio_api/mcp/`

## Tools

| Tool | Arguments |
| ---- | --------- |
| `DeepClip_detect_image_forgery` | `file`, `mode` |
| `DeepClip_detect_video_forgery` | `file`, `mode`, `num_frames` (1 to 40, default 20), `agg_mode` (`conf`, `mean` or `vote`) |

- `file` is a public `http(s)` URL that points straight at the media file. Files attached to a chat and local paths do
  not work.
- `mode` is `fast` (default, DeepClip-B0) or `pro` (DeepClip-B5, slower but more accurate).
- Limits: images up to 10 MB; videos up to 50 MB and 120 seconds. Requests run one at a time on a shared CPU.

Both tools return `face_found`, `prob` (probability that the face is fake, 0 to 1), `artifacts` (scores per face
region: face, eyes, nose, mouth) and `model`.

## Examples

Replace the URL with a direct link to your own file.

1. "Is the face in this photo a deepfake? `https://example.com/portrait.jpg`"
2. "Check this video for face manipulation and tell me which regions look altered. `https://example.com/clip.mp4`"
3. "Run the most accurate check (pro mode) on this image. `https://example.com/portrait.jpg`"

## Reading the result

The score is a statistical estimate from a model trained on FaceForensics++ face swaps and reenactments. It can miss
other kinds of manipulation and can be wrong on heavily compressed or dark media. It is not proof, and should not be
the only basis for a decision about a person. For non-commercial research and education only.

## Troubleshooting

| Problem | What to do |
| ------- | ---------- |
| `face_found: false` | Treat it as no result, not as 50%. Use a sharper image or clip with a clearly visible, front-facing face. |
| The URL is rejected or cannot be read | Use a direct file link that opens without signing in. Some sites block automated downloads. |
| File too large or video too long | Stay within the limits above. |
| The first call is very slow or times out | The server may be waking up or loading a model. Wait a minute and try again. |
| The request waits | Another request is running. Try again shortly. |

## Privacy and support

- [Privacy policy](../PRIVACY.md)
- Support, bugs and security concerns: [GitHub Issues](https://github.com/SEOYUNJE/DeepClip/issues)
