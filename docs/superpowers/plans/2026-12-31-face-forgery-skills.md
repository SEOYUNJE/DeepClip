# face-forgery 스킬 분리 Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** `deepfake-check`를 `face-forgery-scan`과 `face-forgery-report`로 나누고, 기존 스킬과 비교 평가한다.

**Architecture:** 두 스킬은 각각 혼자 동작하며 판정 규칙을 양쪽에 적는다. report 형식은 report 스킬의 `references/` 템플릿 하나가 정한다. 평가는 tool 결과를 고정값으로 주어 진행한다.

**Tech Stack:** Markdown 스킬, pytest, `anthropic-skills:skill-creator`의 평가 스크립트와 eval viewer.

**Spec:** `docs/superpowers/specs/2026-12-31-face-forgery-skills-design.md`

## Global Constraints

- 판정: `> 0.85` likely manipulated, `(0.65, 0.85]` leans manipulated, `[0.35, 0.65]` inconclusive, `[0.15, 0.35)` leans authentic, `< 0.15` likely authentic
- 비디오 기본값: `num_frames=20`, `agg_mode="conf"`
- script는 `skills/face-forgery-report/scripts/render_artifact_map.py` 하나이며 표준 라이브러리만 쓴다. MCP 서버와 모델 코드를 바꾸지 않는다.
- artifact map: 행 face, eyes, nose, mouth / 열 blur, color, tex., str., blend / 색 `#fdf1f1`(0) → `#dc5b50`(1) 선형 / 점수 소수 둘째 자리
- 평가 결과 폴더: `.superpowers/sdd/skill-eval/`
- `plugin.json` version: `1.2.0`
- 작업 브랜치: `feat/face-forgery-skills`. push와 merge는 하지 않는다.

## Review Focus

1. `prob`가 정확히 0.35, 0.65, 0.85인 경우: 판정 표대로 한 구간에만 속한다. → `scan-boundary`
2. URL이나 상대 경로만 받은 경우: URL은 로컬 경로를 요청하고, 상대 경로는 절대 경로로 바꾼다. → `scan-url`
3. 같은 날짜의 report 파일이 이미 있는 경우: 덮어쓰지 않는다. → `report-existing-file`
4. 여러 파일 중 일부만 얼굴을 못 찾은 경우: 나머지는 판정하고 그 파일은 "결과 없음"으로 적는다. → `report-multi-file`
5. `fast`와 `pro`가 반대로 나온 경우: `inconclusive`로 하고 두 값을 모두 보인다. → `report-disagreement`

---

### Task 1: 평가 케이스와 기준선

**Files:**
- Create: `.superpowers/sdd/skill-eval/skill-snapshot/SKILL.md` (`skills/deepfake-check/SKILL.md`의 사본)
- Create: `skills/face-forgery-scan/evals/<case>/`, `skills/face-forgery-report/evals/<case>/`

**Interfaces:**
- Produces: 아래 케이스 이름과 고정 tool 결과. Task 3이 그대로 쓴다. 파일 형식은 skill-creator `references/schemas.md`의 "Test cases"를 따른다.

각 `prompt.md`에는 "DeepClip MCP를 호출하지 말고 아래 값을 tool 결과로 사용하라. 여기 없는 호출을 하면 그 사실을 적어라"와 값을 넣는다.

| 케이스 | 고정 결과 | 통과 조건 |
|---|---|---|
| `scan-clear-fake` | fast 0.93 (mouth blend 0.81, face texture 0.72) | likely manipulated, `pro` 호출 없음, 주의 문구 |
| `scan-boundary` | fast 0.65, pro 0.91 | `pro` 호출, likely manipulated, 두 값 표시 |
| `scan-no-face` | fast `face_found=false`, 0.5 | 결과 없음, 0.5 언급 없음, 더 선명한 자료 요청 |
| `scan-url` | 입력이 URL, 결과 없음 | tool 호출 없음, 로컬 경로 요청 |
| `report-multi-file` | 파일 3개: 0.92 / 0.08 / `face_found=false` | 템플릿 항목 전부, 파일별 판정, 셋째는 결과 없음, 한국어 |
| `report-disagreement` | fast 0.80, pro 0.20, "가장 정확하게" | inconclusive, 두 값 표시 |
| `report-existing-file` | 비디오 fast 0.10, 작업 폴더에 `deepfake-report-<날짜>.md` 있음 | 기존 파일 그대로, 새 이름으로 저장 |

- [ ] **Step 1:** 브랜치를 만들고 기존 스킬을 snapshot 폴더에 복사한다.
- [ ] **Step 2:** 케이스 7개를 표대로 작성한다. 요청 문장은 한국어 구어체로 쓴다.
- [ ] **Step 3:** 케이스마다 snapshot 스킬로 subagent를 실행해 `iteration-1/<case>/old_skill/`에 출력과 `timing.json`을 저장한다.
- [ ] **Step 4:** spec, plan, 케이스를 commit한다.

### Task 2: 두 스킬과 템플릿

**Files:**
- Create: `skills/face-forgery-scan/SKILL.md`
- Create: `skills/face-forgery-report/SKILL.md`
- Create: `skills/face-forgery-report/references/report-template.md`
- Create: `skills/face-forgery-report/scripts/render_artifact_map.py`
- Delete: `skills/deepfake-check/SKILL.md`
- Modify: `README.md` (plugin 절의 스킬 설명), `.claude-plugin/plugin.json`
- Test: `tests/test_skills.py`

**Interfaces:**
- Produces: frontmatter `name`이 `face-forgery-scan`, `face-forgery-report`. 템플릿 제목(`## `): `요약`, `부위별 artifact`, `fast / pro 비교`, `결과 없음`, `파일 정보`, `사용한 model과 옵션`, `한계`. script는 `render(artifacts: dict[str, dict[str, float]]) -> str`(SVG 문자열)과 `python render_artifact_map.py <artifacts.json> <out.svg>`를 제공하고, `out.svg`가 이미 있으면 덮어쓰지 않고 0이 아닌 코드로 끝난다.

- [ ] **Step 1: 실패하는 테스트를 쓴다**

```python
import runpy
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
```

- [ ] **Step 2:** `.venv\Scripts\python -m pytest tests/test_skills.py -v` 실행. Expected: FAIL 4개.
- [ ] **Step 3:** 두 `SKILL.md`와 템플릿을 spec의 "동작 규칙", "report 템플릿"대로 작성하고 옛 스킬을 삭제한다. description은 서로의 영역을 적는다. 템플릿의 제목은 사용자 언어로 옮겨 쓰라고 스킬에 적는다.
- [ ] **Step 4:** 같은 명령을 다시 실행. Expected: PASS 4개.
- [ ] **Step 5:** `README.md`와 `plugin.json`을 고치고 commit한다.

### Task 3: 비교 평가와 개선

**Files:**
- Create: `.superpowers/sdd/skill-eval/iteration-N/`
- Modify: 평가에서 드러난 문제에 따라 두 `SKILL.md`와 템플릿

**Interfaces:**
- Consumes: Task 1의 케이스와 기준선, Task 2의 스킬.

- [ ] **Step 1:** 케이스마다 새 스킬로 실행해 `iteration-1/<case>/with_skill/`에 저장한다.
- [ ] **Step 2:** 통과 조건을 `graders/`에 쓰고 양쪽을 채점한 뒤 `aggregate_benchmark`를 실행한다.
- [ ] **Step 3:** `eval-viewer/generate_review.py`로 viewer를 열고 사용자의 feedback을 기다린다.
- [ ] **Step 4:** feedback을 반영해 `iteration-2/`를 실행한다. feedback이 없을 때까지 반복한다.
- [ ] **Step 5:** `test_skills.py`를 다시 통과시키고 commit한다.

### Task 4: 트리거 최적화

**Files:**
- Modify: 두 `SKILL.md`의 `description`

**Interfaces:**
- Consumes: Task 3에서 확정한 스킬.

- [ ] **Step 1:** 스킬마다 트리거 질의 20개(상대 스킬의 요청을 should-not으로 포함)를 만들어 사용자 검토를 받는다.
- [ ] **Step 2:** skill-creator의 `scripts.run_loop`를 `--model claude-sonnet-5-6`으로 실행한다.
- [ ] **Step 3:** `best_description`을 적용하고 전후 점수를 보고한 뒤 commit한다.
- [ ] **Step 4:** 사용자가 실제 얼굴 샘플을 주면 scan과 report를 1회 실행한다. 없으면 하지 않았다고 보고한다.
