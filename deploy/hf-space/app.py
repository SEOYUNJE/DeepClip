"""DeepClip as a remote MCP server: a Gradio app whose two functions are the MCP tools.

Run `python app.py`; the MCP endpoint is `/gradio_api/mcp/`. A client passes a public http(s) URL as `file`.
The function names are the MCP tool names, so they must stay `detect_image_forgery` / `detect_video_forgery`.
"""

import threading
from typing import Literal

import gradio as gr

from deepclip_mcp import predictors
from deepclip_mcp.checks import run_image_check, run_video_check
from deepclip_mcp.guards import MediaRejected, validate_media, validate_num_frames

__all__ = ["build_demo", "detect_image_forgery", "detect_video_forgery", "start_preload"]

_preload_thread: threading.Thread | None = None


def start_preload() -> threading.Thread:
    """Load the 'fast' image model in a daemon thread so the first request does not wait for it."""
    global _preload_thread
    if _preload_thread is None:
        _preload_thread = threading.Thread(
            target=predictors.image_predictor, args=(predictors.MODELS["fast"],), daemon=True
        )
        _preload_thread.start()
    return _preload_thread


def detect_image_forgery(file: str, mode: Literal["fast", "pro"] = "fast") -> dict:
    """Check whether the face in an image has been manipulated (deepfake / face forgery) with DeepClip.

    DeepClip finds the largest face in the image, crops it, and returns how likely it is that the face is fake,
    plus which forgery artifacts are visible in which face region.
    The first call with the 'pro' mode loads that model, so it can take a while.

    This is a statistical estimate from a model, not proof; say so when reporting the result.

    Args:
        file: A public http or https URL of an image file (jpg, png, ...) that contains a face. Max 10 MB.
        mode: 'fast' (default): DeepClip-B0, quick and light. 'pro': DeepClip-B5, slower but more accurate; use it for a second opinion when 'fast' gives a prob near 0.5 or the user asks for the most accurate check.
    """
    try:
        validate_media(str(file), "image")
        return run_image_check(str(file), mode).model_dump()
    except MediaRejected as e:
        raise gr.Error(str(e)) from None


def detect_video_forgery(
    file: str,
    mode: Literal["fast", "pro"] = "fast",
    num_frames: int = 20,
    agg_mode: Literal["conf", "mean", "vote"] = "conf",
) -> dict:
    """Check whether the face in a video has been manipulated (deepfake / face forgery) with DeepClip.

    DeepClip samples num_frames frames evenly across the video, crops the largest face in each frame,
    predicts each frame, and combines them into one result: prob is combined with agg_mode,
    artifacts are averaged over the frames.

    This is a statistical estimate from a model, not proof; say so when reporting the result.

    Args:
        file: A public http or https URL of a video file (mp4, avi, mov, ...) that shows a face. Max 50 MB and 120 seconds.
        mode: 'fast' (default): DeepClip-B0, quick and light. 'pro': DeepClip-B5, slower but more accurate; use it for a second opinion when 'fast' gives a prob near 0.5 or the user asks for the most accurate check.
        num_frames: How many frames to sample evenly across the whole video, from 1 to 40 (default 20). More frames is slower but steadier.
        agg_mode: How the per-frame fake probabilities are combined into one prob. 'conf' (default): mean of the confident frames (>0.8 or <0.2) when enough frames agree, otherwise the mean. 'mean': plain mean of all frames. 'vote': share of frames whose probability is over 0.5.
    """
    try:
        validate_num_frames(num_frames)
        validate_media(str(file), "video")
        return run_video_check(str(file), mode, num_frames, agg_mode).model_dump()
    except MediaRejected as e:
        raise gr.Error(str(e)) from None


def build_demo() -> gr.Blocks:
    """The minimal UI; only the two functions above are exposed as MCP tools."""
    with gr.Blocks(title="DeepClip MCP", delete_cache=(60, 300)) as demo:
        gr.Markdown(
            "# DeepClip MCP\nFace forgery (deepfake) check. A statistical estimate, not proof. "
            "MCP endpoint: `/gradio_api/mcp/`."
        )
        with gr.Tab("Image"):
            img = gr.File(label="Image", type="filepath")
            img_mode = gr.Radio(["fast", "pro"], value="fast", label="mode")
            img_out = gr.JSON(label="Result")
            gr.Button("Check image").click(
                detect_image_forgery, [img, img_mode], img_out, api_name="detect_image_forgery"
            )
        with gr.Tab("Video"):
            vid = gr.File(label="Video", type="filepath")
            vid_mode = gr.Radio(["fast", "pro"], value="fast", label="mode")
            vid_frames = gr.Slider(1, 40, value=20, step=1, label="num_frames")
            vid_agg = gr.Radio(["conf", "mean", "vote"], value="conf", label="agg_mode")
            vid_out = gr.JSON(label="Result")
            gr.Button("Check video").click(
                detect_video_forgery,
                [vid, vid_mode, vid_frames, vid_agg],
                vid_out,
                api_name="detect_video_forgery",
            )
    demo.queue(default_concurrency_limit=1, max_size=4)
    return demo


if __name__ == "__main__":
    start_preload()
    build_demo().launch(mcp_server=True)
