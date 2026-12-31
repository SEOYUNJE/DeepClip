# face-forgery 스킬 분리 설계

상태: 방향 승인됨 (2026-12-31, 판정/보고서 분리)

## 의도

`skills/deepfake-check`를 이름이 다른 두 스킬로 나누고, report format을 `references/`의 템플릿으로 옮기며, 현재 스킬과 비교해 성능을 측정한다. 여기서 성능은 Claude가 스킬을 따르는 정도(트리거, 절차, 형식)다.

## 목표

- `face-forgery-scan`: "이 사진 가짜야?" 같은 질문에 판정, 확률, model, 주의 문구를 담은 짧은 답을 낸다.
- `face-forgery-report`: 근거 정리, 제출용 문서, 여러 파일 요청에 `references/report-template.md`를 채운 report 파일을 만든다.
- 현재 스킬을 기준선으로 한 평가 결과를 남긴다.

## 하지 않는 것

- 모델의 탐지 정확도 측정이나 개선
- MCP 서버, 원격 Gradio 도구(`file` URL을 받는 쪽) 변경
- artifact map 생성 외의 `scripts/` 추가

## 접근

| 안 | 장점 | 단점 |
|---|---|---|
| **판정 / 보고서 (선택)** | 결과물이 달라 트리거와 형식이 분명하다 | 판정 기준을 두 스킬에 함께 적어야 한다 |
| 이미지 / 비디오 | tool과 1:1로 대응한다 | 절차와 report가 거의 같아 중복이 크다 |
| 하나 유지, 템플릿만 추가 | 가장 작다 | 두 개로 나누려는 요청을 충족하지 못한다 |

## 동작 규칙

두 스킬은 각각 혼자 동작해야 하므로 아래 규칙을 양쪽에 적는다.

### 판정 구간 (경계값 겹침 제거)

| `prob` | 판정 |
|---|---|
| > 0.85 | likely manipulated |
| 0.65 초과, 0.85 이하 | leans manipulated |
| 0.35 이상, 0.65 이하 | inconclusive |
| 0.15 이상, 0.35 미만 | leans authentic |
| < 0.15 | likely authentic |

### 절차

- 절대 경로의 로컬 파일만 받는다. 첫 호출 전에 model 로딩으로 시간이 걸릴 수 있다고 알린다.
- `fast`를 먼저 실행하고, `inconclusive`이거나 사용자가 가장 정확한 검사를 원하면 `pro`를 실행한다.
- 두 결과가 있으면 둘 다 보여 주고 `pro`로 판정한다. 단, `fast`가 `inconclusive` 밖이었고 `pro`가 0.5 반대쪽이면 `inconclusive`로 한다. (작성자 판단)
- `face_found: false`는 "결과 없음"이다. 확률 0.5를 보여 주지 않고, 더 선명한 정면 자료를 요청한다.
- artifact는 0.5 이상인 것 중 높은 순으로 2~3개를 말하고, 판정이 authentic 쪽이면 생략한다.
- 통계적 추정이며 증거가 아니라는 주의 문구를 항상 넣고, 진짜 또는 가짜라고 단정하지 않는다.
- 비디오 옵션 기본값은 `num_frames=20`, `agg_mode="conf"`다.

### 트리거 경계

파일 하나에 대한 질문은 scan, 문서·근거·제출·여러 파일은 report다. 각 description에 상대 스킬의 영역을 적는다.

## report 템플릿

`skills/face-forgery-report/references/report-template.md`. 시안 A(판정 우선)를 따른다(사용자 선택). 순서: 요약(파일별 판정), 부위별 artifact, `fast`/`pro` 비교, 결과 없음 파일, 파일 정보, 사용한 model과 옵션, 한계.

부위별 artifact는 `assets/artifact_map.png`처럼 색을 넣은 region × type map이다(사용자 요청).

- 행은 face, eyes, nose, mouth, 열은 blur, color, tex., str., blend다.
- 칸 색은 0의 `#fdf1f1`에서 1의 `#dc5b50`까지 선형으로 정하고, 칸에 점수를 소수 둘째 자리로 적는다. (작성자 판단)
- Markdown 표는 칸에 색을 넣을 수 없으므로 `scripts/render_artifact_map.py`가 SVG를 만들고 report가 이미지로 넣는다. SVG는 report와 같은 폴더에 둔다. (작성자 판단)
- 판정이 authentic 쪽이거나 결과가 없는 파일에는 map을 만들지 않는다.
- `fast`와 `pro`가 서로 반대라서 `inconclusive`이면 두 map을 모두 넣는다(사용자 결정).

- 사용자의 언어로 작성한다.
- 현재 작업 폴더에 `deepfake-report-<날짜>.md`로 저장한다. 같은 이름이 있으면 덮어쓰지 않는다. (작성자 판단)
- 해당 없는 항목은 지우지 않고 "해당 없음"으로 둔다. (작성자 판단)

## 평가

- 기준선: 현재 `deepfake-check`의 사본.
- 주 평가는 tool 결과를 고정값으로 준 테스트 케이스로 한다. 경계값, `fast`/`pro` 불일치, `face_found: false`를 실제 샘플 없이 재현할 수 있다. (작성자 판단)
- 실제 파일 확인은 사용자가 샘플을 주면 1회 한다. 주지 않으면 하지 않았다고 결과에 적는다.
- 결과는 `.superpowers/sdd/skill-eval/`에 두고 eval viewer로 사용자가 검토한다.
- 마지막에 두 description의 트리거 평가를 한다.

## 함께 바꿀 것

- `skills/deepfake-check/` 삭제
- `README.md`의 스킬 이름과 설명
- `.claude-plugin/plugin.json` version 1.1.0 → 1.2.0

## 구현자에게 맡기는 것

SKILL.md 문장, 템플릿의 세부 배치, 테스트 요청 문장.
