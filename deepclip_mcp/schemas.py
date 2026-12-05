"""Input types and the output schema shared by the deepclip-mcp tools.

Only pydantic is imported here (it comes with the MCP SDK), never deepclip, so the server still starts without torch.
"""

from typing import Annotated, Literal

from pydantic import BaseModel, Field

__all__ = ["AggMode", "ForgeryResult", "Mode"]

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

AggMode = Annotated[
    Literal["conf", "mean", "vote"],
    Field(
        description=(
            "How the per-frame fake probabilities are combined into one prob. "
            "'conf' (default): mean of the confident frames (>0.8 or <0.2) when enough frames agree, otherwise the mean. "
            "'mean': plain mean of all frames. "
            "'vote': share of frames whose probability is over 0.5."
        )
    ),
]


class ForgeryResult(BaseModel):
    """Result of a DeepClip forgery check, returned as the tool's structured output."""

    face_found: bool = Field(
        description=(
            "False when no face was found or the file could not be read or processed. "
            'In that case prob is 0.5 and artifacts is null; treat it as "no result", not as an uncertain verdict.'
        )
    )
    prob: float = Field(
        ge=0.0,
        le=1.0,
        description=(
            "Probability that the face is fake. Above 0.5 leans fake, below 0.5 leans real; "
            "the closer to 0 or 1, the more confident the model."
        ),
    )
    artifacts: dict[str, dict[str, float]] | None = Field(
        description=(
            "{region: {artifact type: probability 0-1}}, e.g. artifacts['mouth']['blur']. "
            "Regions: face, eyes, nose, mouth. Artifact types: blur, color, texture, structure, blend. "
            "A high value means that artifact is likely visible in that region; use it to explain why the face looks fake."
        )
    )
    model: str = Field(description="The DeepClip model that was used.")
