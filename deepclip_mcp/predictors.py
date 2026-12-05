"""DeepClip models behind the deepclip-mcp tools, loaded on first use and then cached.

deepclip is imported inside the functions, not at module level: importing it runs deepclip/__init__.py, which loads
torch and timm (30s+ on Windows), and MCP clients give up when the server takes over 30s to answer.
"""

from functools import lru_cache

__all__ = ["MODELS", "image_predictor", "video_predictor"]

# "fast" = EfficientNet-B0 backbone (224x224 input), "pro" = EfficientNet-B5 backbone (384x384 input)
MODELS = {
    "fast": "deepclip_b0_v2_ap",
    "pro": "deepclip_b5_v2_ap",
}


@lru_cache(maxsize=4)
def image_predictor(model_name: str):
    from deepclip.detect import ClipImagePredictor

    return ClipImagePredictor(model_name=model_name)


@lru_cache(maxsize=4)
def video_predictor(model_name: str):
    from deepclip.detect import ClipVideoPredictor

    return ClipVideoPredictor(model_name=model_name)
