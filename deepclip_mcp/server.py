import contextlib
import sys
from functools import lru_cache
from typing import Annotated, Literal

# The MCP server lives outside the deepclip package on purpose: importing anything under deepclip runs
# deepclip/__init__.py, which loads torch and timm (30s+ on Windows), and MCP clients give up when the server
# takes over 30s to answer. Only mcp and pydantic are imported at startup; deepclip is imported on the first tool call.

# deepclip_mcp needs the optional extra "mcp" (the MCP SDK and ultralytics).
# The `deepclip-mcp` command is installed even without it, so fail here with how to install it.
try:
    from mcp.server import MCPServer
except ModuleNotFoundError as e:
    if e.name not in ("mcp", "mcp.server"):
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

# Create the MCP server named "deepclip"; the @mcp.tool() functions below are exposed to AI agents as its tools
mcp = MCPServer("deepclip")

# "fast" = EfficientNet-B0 backbone (224x224 input), "pro" = EfficientNet-B5 backbone (384x384 input)
MODELS = {
    "fast": "deepclip_b0_v2_ap",
    "pro": "deepclip_b5_v2_ap",
}

Mode = Annotated[
    Literal["fast", "pro"],
    Field(
        description=(
            "'fast' (default): DeepClip-B0, quick and light, fine on CPU. "
            "'pro': DeepClip-B5, slower and heavier but more accurate; "
            "use it for a second opinion when 'fast' gives a prob near 0.5 or the user asks for the most accurate check."
        )
    ),
]


@lru_cache(maxsize=4)
def _image_predictor(model_name: str):
    from deepclip.detect import ClipImagePredictor

    return ClipImagePredictor(model_name=model_name)


@lru_cache(maxsize=4)
def _video_predictor(model_name: str):
    from deepclip.detect import ClipVideoPredictor

    return ClipVideoPredictor(model_name=model_name)


@mcp.tool()
def detect_image_forgery(
    image_path: Annotated[
        str,
        Field(
            description="Absolute path to a local image file (jpg, png, ...) that contains a face."
        ),
    ],
    mode: Mode = "fast",
) -> dict:
    """Check whether the face in an image has been manipulated (deepfake / face forgery) with DeepClip.

    DeepClip finds the largest face in the image, crops it, and returns how likely it is
    that the face is fake, plus which forgery artifacts are visible in which face region.
    The first call with a given mode downloads the model weights and loads the model, so it can take a while.

    Returns a dict:
        face_found (bool): False when no face was found or the file could not be read or processed.
            In that case prob is 0.5 and artifacts is null; treat it as "no result", not as an uncertain verdict.
        prob (float, 0-1): probability that the face is fake. Above 0.5 leans fake, below 0.5 leans real;
            the closer to 0 or 1, the more confident the model.
        artifacts (dict | null): {region: {artifact type: probability 0-1}}, e.g. artifacts["mouth"]["blur"].
            region        : "face", "eyes", "nose", "mouth"
            artifact type : "blur", "color", "texture", "structure", "blend"
            A high value means that artifact is likely visible in that region; use it to explain
            why the face looks fake (for example, a blurry, badly blended mouth).
        model (str): the DeepClip model that was used.

    This is a statistical estimate from a model, not proof; say so when reporting the result.
    """
    model_name = MODELS[mode]
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries the MCP protocol
        r = _image_predictor(model_name).predict_img_artifacts(image_path)
    return {"face_found": r["artifacts"] is not None, **r, "model": model_name}


@mcp.tool()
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
    agg_mode: Annotated[
        Literal["conf", "mean", "vote"],
        Field(
            description=(
                "How the per-frame fake probabilities are combined into one prob. "
                "'conf' (default): mean of the confident frames (>0.8 or <0.2) when enough frames agree, otherwise the mean. "
                "'mean': plain mean of all frames. "
                "'vote': share of frames whose probability is over 0.5."
            )
        ),
    ] = "conf",
) -> dict:
    """Check whether the face in a video has been manipulated (deepfake / face forgery) with DeepClip.

    DeepClip samples num_frames frames evenly across the video, crops the largest face in each frame,
    predicts each frame, and combines them into one result.
    The first call with a given mode downloads the model weights and loads the model, so it can take a while.

    Returns a dict:
        face_found (bool): False when no face was found in any sampled frame or the video could not be read or processed.
            In that case prob is 0.5 and artifacts is null; treat it as "no result", not as an uncertain verdict.
        prob (float, 0-1): probability that the video's face is fake, combined over the frames with agg_mode.
            Above 0.5 leans fake, below 0.5 leans real; the closer to 0 or 1, the more confident the model.
        artifacts (dict | null): {region: {artifact type: probability 0-1}}, averaged over the frames,
            e.g. artifacts["eyes"]["texture"].
            region        : "face", "eyes", "nose", "mouth"
            artifact type : "blur", "color", "texture", "structure", "blend"
            A high value means that artifact is likely visible in that region; use it to explain
            why the face looks fake.
        model (str): the DeepClip model that was used.

    This is a statistical estimate from a model, not proof; say so when reporting the result.
    """
    model_name = MODELS[mode]
    with contextlib.redirect_stdout(sys.stderr):  # stdout carries the MCP protocol
        r = _video_predictor(model_name).predict_video_artifacts(
            video_path, num_frames, agg_mode
        )
    return {"face_found": r["artifacts"] is not None, **r, "model": model_name}


def main():
    mcp.run()


if __name__ == "__main__":
    main()
