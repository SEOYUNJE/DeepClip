"""The forgery checks shared by the local MCP server and the remote (Gradio) app.

Imports only pydantic (via schemas) and predictors, never the MCP SDK, so it works next to any `mcp` version.
predictors is used through the module so tests can replace its functions.
"""

import contextlib
import sys

from deepclip_mcp import predictors
from deepclip_mcp.schemas import AggMode, ForgeryResult, Mode

__all__ = ["run_image_check", "run_video_check"]


def run_image_check(path: str, mode: Mode) -> ForgeryResult:
    """Run DeepClip on one image file."""
    model_name = predictors.MODELS[mode]
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries the MCP protocol
        r = predictors.image_predictor(model_name).predict_img_artifacts(path)
    return ForgeryResult(face_found=r["artifacts"] is not None, **r, model=model_name)


def run_video_check(
    path: str, mode: Mode, num_frames: int, agg_mode: AggMode
) -> ForgeryResult:
    """Run DeepClip on one video file."""
    model_name = predictors.MODELS[mode]
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries the MCP protocol
        r = predictors.video_predictor(model_name).predict_video_artifacts(
            path, num_frames, agg_mode
        )
    return ForgeryResult(face_found=r["artifacts"] is not None, **r, model=model_name)
