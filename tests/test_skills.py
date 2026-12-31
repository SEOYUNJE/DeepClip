import runpy
import subprocess
import sys
from pathlib import Path

SKILLS = Path(__file__).parents[1] / "skills"
NAMES = ["face-forgery-scan", "face-forgery-report"]
BOUNDS = ["> 0.85", "0.65 < prob <= 0.85", "0.35 <= prob <= 0.65", "0.15 <= prob < 0.35", "< 0.15"]
SECTIONS = ["요약", "부위별 artifact", "fast / pro 비교", "결과 없음", "파일 정보", "사용한 model과 옵션", "한계"]


def read(path):
    return (SKILLS / path).read_text(encoding="utf-8")


def test_only_new_skills():
    assert sorted(p.parent.name for p in SKILLS.glob("*/SKILL.md")) == sorted(NAMES)


def test_names_and_verdict_bounds():
    for name in NAMES:
        text = read(f"{name}/SKILL.md")
        assert f"name: {name}" in text
        assert all(bound in text for bound in BOUNDS)


def test_report_template():
    assert "references/report-template.md" in read("face-forgery-report/SKILL.md")
    template = read("face-forgery-report/references/report-template.md")
    assert [line[3:] for line in template.splitlines() if line.startswith("## ")] == SECTIONS


def test_artifact_map():
    script = SKILLS / "face-forgery-report/scripts/render_artifact_map.py"
    render = runpy.run_path(str(script))["render"]
    types = ["blur", "color", "texture", "structure", "blend"]
    artifacts = {r: dict.fromkeys(types, 0.0) for r in ["face", "eyes", "nose", "mouth"]}
    artifacts["mouth"]["blend"] = 1.0
    svg = render(artifacts)
    assert svg.startswith("<svg")
    assert svg.count("#fdf1f1") == 19 and svg.count("#dc5b50") == 1
    assert "1.00" in svg and "tex." in svg


def test_artifact_map_cli_keeps_existing_file(tmp_path):
    source = tmp_path / "a.json"
    source.write_text('{"face": {"blur": 0.5}}', encoding="utf-8")
    out = tmp_path / "a.svg"
    out.write_text("keep", encoding="utf-8")
    script = SKILLS / "face-forgery-report/scripts/render_artifact_map.py"
    done = subprocess.run([sys.executable, str(script), str(source), str(out)], capture_output=True)
    assert done.returncode != 0
    assert out.read_text(encoding="utf-8") == "keep"
    fresh = tmp_path / "b.svg"
    subprocess.run([sys.executable, str(script), str(source), str(fresh)], check=True)
    assert fresh.read_text(encoding="utf-8").startswith("<svg")


def test_unreadable_non_ascii_path_is_not_blamed_on_image_quality():
    for name in NAMES:
        text = read(f"{name}/SKILL.md")
        assert "non-ASCII" in text and "ASCII-named temporary copy" in text


def test_map_links_and_command_survive_spaces_in_names():
    template = read("face-forgery-report/references/report-template.md")
    links = [line for line in template.splitlines() if line.startswith("![")]
    assert links and all("](<" in line and line.endswith(">)") for line in links)
    assert '"<artifacts.json>" "<map.svg>"' in read("face-forgery-report/SKILL.md")


def test_report_reuses_earlier_results():
    assert "Reuse results already obtained in this conversation" in read("face-forgery-report/SKILL.md")


def test_report_omits_artifacts_for_authentic_verdicts():
    assert "leans authentic, write 해당 없음" in read("face-forgery-report/SKILL.md")


def test_failed_pro_run_keeps_the_fast_result():
    for name in NAMES:
        assert "keep the `fast` result and say that `pro` failed" in read(f"{name}/SKILL.md")
