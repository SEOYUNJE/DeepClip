import os

import pytest

import mcp_tools
from deepclip_mcp.checks import run_image_check

pytestmark = pytest.mark.skipif(
    os.environ.get("DEEPCLIP_PARITY") != "1", reason="set DEEPCLIP_PARITY=1 (needs the real model weights)"
)


@pytest.mark.parametrize("mode", ["fast", "pro"])
def test_same_image_same_result_local_and_space_function(mode):
    path = os.environ.get("DEEPCLIP_PARITY_IMAGE")
    if not path:
        pytest.skip("set DEEPCLIP_PARITY_IMAGE to an image path")
    local = run_image_check(path, mode).model_dump()
    remote = mcp_tools.detect_image_forgery(path, mode)
    assert abs(local["prob"] - remote["prob"]) <= 1e-6
    assert local["artifacts"] == remote["artifacts"]
