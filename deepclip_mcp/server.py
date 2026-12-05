"""The deepclip MCP server and its tools.

At startup only the MCP SDK and pydantic are imported; deepclip (and torch) is imported on the first tool call,
see predictors.py.
"""

import contextlib
import sys
from typing import Annotated

# deepclip_mcp needs the optional extra "mcp" (the MCP SDK and ultralytics).
# The `deepclip-mcp` command is installed even without it, so fail here with how to install it.
try:
    from mcp.server import MCPServer
    from mcp.types import ToolAnnotations
except ModuleNotFoundError as e:
    if e.name not in ("mcp", "mcp.server", "mcp.types"):
        raise
    raise ModuleNotFoundError(
        "deepclip-mcp needs the MCP Python SDK (mcp>=2.0.0), which is not installed.\n"
        "Install deepclip with the 'mcp' extra:\n\n"
        '    pip install "deepclip[mcp]"\n\n'
        'or run it without installing: uvx --from "deepclip[mcp]" deepclip-mcp',
        name="mcp",
    ) from None
except (
    ImportError
):  # mcp 1.x is installed: it has no MCPServer (FastMCP was renamed in 2.x)
    raise ImportError(
        "deepclip-mcp needs mcp>=2.0.0, but an older mcp is installed.\n"
        "Upgrade it:\n\n"
        '    pip install -U "deepclip[mcp]"'
    ) from None
from pydantic import Field

from deepclip_mcp.predictors import MODELS, image_predictor, video_predictor
from deepclip_mcp.schemas import AggMode, ForgeryResult, Mode

__all__ = ["main", "mcp"]

mcp = MCPServer(
    "deepclip",
    instructions=(
        "DeepClip checks whether a face in a local image or video has been manipulated (deepfake / face forgery). "
        "Pass absolute file paths. Results are statistical estimates from a model, not proof."
    ),
)


# Both tools only read a local file and run a model on it: no side effects, same input gives the same result.
# (The model weights are downloaded on first use, but that is a cache fill, not interaction with the outside world.)
def _read_only(title: str) -> ToolAnnotations:
    return ToolAnnotations(
        title=title,
        readOnlyHint=True,
        destructiveHint=False,
        idempotentHint=True,
        openWorldHint=False,
    )


@mcp.tool(annotations=_read_only("Detect Image Forgery"))
def detect_image_forgery(
    image_path: Annotated[
        str,
        Field(
            description="Absolute path to a local image file (jpg, png, ...) that contains a face."
        ),
    ],
    mode: Mode = "fast",
) -> ForgeryResult:
    """Check whether the face in an image has been manipulated (deepfake / face forgery) with DeepClip.

    DeepClip finds the largest face in the image, crops it, and returns how likely it is that the face is fake,
    plus which forgery artifacts are visible in which face region.
    The first call with a given mode downloads the model weights and loads the model, so it can take a while.

    This is a statistical estimate from a model, not proof; say so when reporting the result.
    """
    model_name = MODELS[mode]
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries the MCP protocol
        r = image_predictor(model_name).predict_img_artifacts(image_path)
    return ForgeryResult(face_found=r["artifacts"] is not None, **r, model=model_name)


@mcp.tool(annotations=_read_only("Detect Video Forgery"))
def detect_video_forgery(
    video_path: Annotated[
        str,
        Field(
            description="Absolute path to a local video file (mp4, avi, mov, ...) that shows a face."
        ),
    ],
    mode: Mode = "fast",
    num_frames: Annotated[
        int,
        Field(
            ge=1,
            le=200,
            description="How many frames to sample evenly across the whole video. More frames is slower but steadier.",
        ),
    ] = 20,
    agg_mode: AggMode = "conf",
) -> ForgeryResult:
    """Check whether the face in a video has been manipulated (deepfake / face forgery) with DeepClip.

    DeepClip samples num_frames frames evenly across the video, crops the largest face in each frame,
    predicts each frame, and combines them into one result: prob is combined with agg_mode,
    artifacts are averaged over the frames.
    The first call with a given mode downloads the model weights and loads the model, so it can take a while.

    This is a statistical estimate from a model, not proof; say so when reporting the result.
    """
    model_name = MODELS[mode]
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries the MCP protocol
        r = video_predictor(model_name).predict_video_artifacts(
            video_path, num_frames, agg_mode
        )
    return ForgeryResult(face_found=r["artifacts"] is not None, **r, model=model_name)


def main() -> None:
    """Run the server over stdio (entry point of the `deepclip-mcp` command)."""
    mcp.run()


if (
    __name__ == "__main__"
):  # python -m deepclip_mcp.server (kept for v1.4.1 users; prefer python -m deepclip_mcp)
    main()
