import pytest

from deepclip_mcp import predictors
from deepclip_mcp.checks import run_image_check, run_video_check
from deepclip_mcp.schemas import ForgeryResult

OK = {"prob": 0.9, "artifacts": {"face": {"blur": 0.1}}}


class FakePredictor:
    def __init__(self, result=OK):
        self.result = result
        self.calls = []

    def predict_img_artifacts(self, *args):
        self.calls.append(args)
        return dict(self.result)

    def predict_video_artifacts(self, *args):
        self.calls.append(args)
        return dict(self.result)


@pytest.fixture
def fake(monkeypatch):
    f = FakePredictor()
    monkeypatch.setattr(predictors, "image_predictor", lambda name: f)
    monkeypatch.setattr(predictors, "video_predictor", lambda name: f)
    return f


def test_fast_and_pro_pick_models(fake):
    assert run_image_check("x", "fast").model == "deepclip_b0_v2_ap"
    assert run_image_check("x", "pro").model == "deepclip_b5_v2_ap"


def test_image_result_fields(fake):
    assert run_image_check("x", "fast") == ForgeryResult(
        face_found=True, prob=0.9, artifacts={"face": {"blur": 0.1}}, model="deepclip_b0_v2_ap"
    )


def test_no_face_result(fake):
    fake.result = {"prob": 0.5, "artifacts": None}
    r = run_image_check("x", "fast")
    assert r.face_found is False and r.prob == 0.5 and r.artifacts is None


def test_video_passes_num_frames_and_agg_mode(fake):
    run_video_check("v.mp4", "fast", 7, "vote")
    assert fake.calls == [("v.mp4", 7, "vote")]
