# DeepClip 원격 MCP 서버 Implementation Plan (A안: Gradio Space)

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 로컬 `deepclip-mcp`와 같은 도구 이름·파라미터·결과 필드·가중치를, Gradio Space의 내장 MCP로 서비스한다. 입력은 공개 URL 또는 업로드한 파일이다.

**Architecture:** 로컬 서버의 검사 본문을 `mcp` SDK에 의존하지 않는 `checks.py`로 분리하고, 크기·종류·길이 검사를 `guards.py`에 둔다. 새 Gradio Space(`KoreaPeter/deepclip-mcp`)의 `app.py`가 두 함수를 `launch(mcp_server=True)`로 노출한다. 업로드, 큐, MCP 엔드포인트는 Gradio가 제공한다.

**Tech Stack:** Python >=3.10, Gradio 6.19(`gradio[mcp]`), pydantic, pytest, 기존 `deepclip`.

**Spec:** `docs/superpowers/specs/2026-12-08-remote-mcp-server-design.md`

## Global Constraints

- 사용자 계정은 Gradio/static SDK Space만 만들 수 있다. Docker Space는 쓰지 않는다.
- `deepclip_mcp/schemas.py`, `deepclip_mcp/predictors.py`는 수정하지 않는다. 로컬 도구의 이름, 파라미터(`image_path`, `video_path`, `mode`, `num_frames`, `agg_mode`), 설명, 동작은 바꾸지 않는다. 기본 의존성과 extra `mcp`(`mcp>=2.0.0,<3.0.0`)는 건드리지 않는다. `requires-python = ">=3.10"`.
- `deepclip_mcp/checks.py`와 `deepclip_mcp/guards.py`는 `mcp` SDK를 임포트하지 않는다(Space의 `gradio[mcp]`와 `mcp` 버전이 충돌할 수 있다).
- 모델은 `MODELS = {"fast": "deepclip_b0_v2_ap", "pro": "deepclip_b5_v2_ap"}`(`predictors.py`)만 쓴다. `HF_TOKEN`은 필요 없다(가중치는 GitHub Releases).
- 한도: 이미지 10MB, 비디오 50MB·120초, `num_frames` 최대 40. 한도는 함수 안에서 추론 전에 검증한다.
- Space: `KoreaPeter/deepclip-mcp`, SDK `gradio`, `sdk_version: 6.19.0`, 무료 CPU. 큐는 `demo.queue(default_concurrency_limit=1, max_size=4)`, 캐시는 `gr.Blocks(delete_cache=(60, 300))`.
- `pyproject.toml`이 main에 push되면 GitHub Actions가 PyPI에 바로 배포한다(`.github/workflows/pypi-publish.yml`). 버전 올리기와 main push는 Task 4에서 사용자 확인 후에만 한다. Space의 `requirements.txt`는 PyPI의 `deepclip[detect]>=1.5.0`을 설치하므로 PyPI 배포가 Space 배포보다 먼저다.
- 커밋 메시지는 gitmoji로 시작하고(`✨`, `♻️`, `✅`, `🔖`, `📝`), 끝에 `Co-Authored-By: Claude Sonnet 5.5 <noreply@anthropic.com>`를 붙인다.
- 이 환경에는 `mcp`, `gradio`가 설치되어 있지 않다. Gradio MCP의 URL 입력, 엔드포인트 경로, 도구 이름 형식은 Task 1에서 확인한 값을 쓴다.

## Review Focus

1. Space에서 쓰는 `checks`/`guards`를 임포트해도 `mcp` SDK가 로드되지 않는다 → Task 2
2. URL이 HTML 페이지나 평문을 돌려주거나 확장자만 `.jpg`인 파일, 이미지 파일을 비디오 도구에 넣은 경우 내용 시그니처로 거부한다 → Task 2, 3
3. 크기 초과, 120초 초과 비디오, `num_frames` 41은 추론 전에 거부한다 → Task 2, 3
4. 얼굴이 없거나 읽을 수 없는 파일은 예외가 아니라 `face_found=false`, `prob=0.5`로 돌려준다(로컬과 동일) → Task 3
5. `fast`와 `pro`가 서로 다른 `model` 값을 돌려준다 → Task 3

---

### Task 1: Gradio MCP 시험 (코드보다 먼저 사실 확인)

**Files:**
- Create: `docs/superpowers/specs/2026-12-08-remote-mcp-spike-notes.md`
- 임시: 시험용 `app.py`(저장소에 커밋하지 않음)

**Interfaces:**
- Produces: 아래 사실의 기록. 이후 Task가 이 값을 쓴다.
  1. MCP 엔드포인트 URL 형식(streamable HTTP)과 `server.json`에 쓸 값
  2. 도구 이름 형식(함수 이름 그대로인지, Space 이름 접두사가 붙는지)
  3. 파일 입력에 공개 URL 문자열이 MCP 호출에서 통하는 컴포넌트(`gr.File`/`gr.Image`/`gr.Video`)
  4. `mode`(`Literal`/`Radio`)와 `num_frames`(`Slider` 8~40 또는 1~40)가 도구 스키마에 어떻게 나오는지
  5. 업로드 흐름(`/gradio_api/upload` 이후 도구에 넘기는 값)과 `gradio[mcp]`가 설치하는 `mcp` 버전

- [ ] **Step 1: 별도 가상환경에 `gradio[mcp]`를 설치한다.** `pip install "gradio[mcp]==6.19.0"` 후 `pip show mcp`로 설치된 `mcp` 버전을 기록한다. 1.x라면 `deepclip[mcp]`와 같은 환경에 둘 수 없다는 뜻이므로 Space 앱 테스트는 이 가상환경에서만 돌린다.

- [ ] **Step 2: 시험용 앱을 로컬에서 띄운다.** 함수 둘(`detect_image_forgery(file, mode)`, `detect_video_forgery(file, mode, num_frames, agg_mode)`)이 입력을 그대로 되돌려주는 가짜 본문이면 충분하다(torch 불필요). `launch(mcp_server=True)`로 실행한다.

- [ ] **Step 3: 위 1~5를 확인한다.** MCP 클라이언트 또는 `curl`로 도구 목록과 스키마를 읽고, 공개 이미지 URL 문자열과 업로드 경로로 각각 호출한다. 컴포넌트별 결과를 비교한다.

- [ ] **Step 4: [사용자 확인 필요] 같은 앱을 HF에 새 Gradio Space `KoreaPeter/deepclip-mcp`로 올려 원격에서도 1~3을 확인한다.** 새 Space 생성과 파일 업로드는 외부에 보이는 작업이다.

- [ ] **Step 5: 결과를 `spike-notes.md`에 표로 기록한다.** 3번(URL 입력)이 어떤 컴포넌트로도 안 되면 여기서 멈추고, 설계 C안(`app.py`에서 FastAPI와 공식 MCP SDK 직접 실행)으로 갈지 사용자와 다시 정한다.

- [ ] **Step 6: 커밋한다**

  ```bash
  git add docs/superpowers/specs/2026-12-08-remote-mcp-spike-notes.md
  git commit -m "📝 Record Gradio MCP spike results"
  ```

---

### Task 2: 검사 함수 분리와 입력 검증 (`checks.py`, `guards.py`)

**Files:**
- Create: `deepclip_mcp/checks.py`, `deepclip_mcp/guards.py`, `tests/conftest.py`(빈 파일 가능)
- Modify: `deepclip_mcp/server.py`(로컬 도구가 `checks`를 호출), `deepclip_mcp/__init__.py`(docstring 파일 목록), `pyproject.toml`(extra `test = ["pytest"]`만 추가, 버전은 올리지 않음)
- Test: `tests/test_checks.py`, `tests/test_guards.py`, `tests/test_local_tools.py`

**Interfaces:**
- Produces (`checks.py`): `run_image_check(path: str, mode: Mode) -> ForgeryResult`, `run_video_check(path: str, mode: Mode, num_frames: int, agg_mode: AggMode) -> ForgeryResult`. 본문은 현재 `server.py`의 두 도구와 같다(stdout을 stderr로 돌리기, `MODELS[mode]`, `face_found=r["artifacts"] is not None`). `Mode`, `AggMode`, `ForgeryResult`는 `schemas.py`에서 가져온다.
- Produces (`guards.py`):
  - 상수 `MAX_IMAGE_BYTES = 10 * 1024 * 1024`, `MAX_VIDEO_BYTES = 50 * 1024 * 1024`, `MAX_VIDEO_SECONDS = 120`, `MAX_NUM_FRAMES = 40`
  - `class MediaRejected(ValueError)`
  - `sniff_kind(path: str) -> Literal["image", "video"] | None` (파일 앞부분 시그니처: PNG/JPEG/GIF/WEBP/BMP는 image, MP4·MOV(`ftyp`)/WebM·MKV(EBML)/AVI(`RIFF....AVI `)는 video)
  - `video_duration_seconds(path: str) -> float` (cv2 사용, 테스트에서 패치하는 지점)
  - `validate_media(path: str, kind: Literal["image", "video"]) -> None` (크기, 종류, 비디오면 길이 검사)
  - `validate_num_frames(num_frames: int) -> None` (1 이상 `MAX_NUM_FRAMES` 이하)

- [ ] **Step 1: `tests/test_guards.py`를 쓴다**(임시 디렉터리에 만든 바이트 파일 사용)

  - `test_sniff_kind_signatures` (parametrize): PNG `\x89PNG\r\n\x1a\n`, JPEG `\xff\xd8\xff`, GIF `GIF89a`, WEBP `RIFF....WEBP` → `"image"`; MP4 `....ftypisom`, WebM `\x1a\x45\xdf\xa3`, AVI `RIFF....AVI ` → `"video"`; 평문, HTML(`<html>`) → `None`
  - `test_text_file_named_jpg_rejected`: 내용이 평문인 `a.jpg` → `MediaRejected`
  - `test_html_page_rejected`: HTML 본문 → `MediaRejected`
  - `test_image_given_to_video_kind_rejected`, `test_video_given_to_image_kind_rejected`
  - `test_image_over_10mb_rejected`: PNG 시그니처 + 10MB 초과 → `MediaRejected`
  - `test_video_over_50mb_rejected`
  - `test_video_over_120s_rejected`: `video_duration_seconds`를 121.0으로 패치 → `MediaRejected`, 메시지에 `"120"`
  - `test_video_at_120s_accepted`: 120.0 → 예외 없음
  - `test_num_frames_bounds`: 0 → `MediaRejected`, 1과 40 → 통과, 41 → `MediaRejected`
  - `test_guards_and_checks_do_not_import_mcp`: 새 서브프로세스에서 `import deepclip_mcp.guards, deepclip_mcp.checks` 후 `"mcp" not in sys.modules`

- [ ] **Step 2: `tests/test_checks.py`를 쓴다.** `deepclip_mcp.predictors.image_predictor`/`video_predictor`를 `monkeypatch`로 가짜 객체로 대체한다(`predict_img_artifacts`는 `{"prob": 0.9, "artifacts": {"face": {"blur": 0.1}}}`, `predict_video_artifacts`도 같은 형태).

  - `test_fast_and_pro_pick_models`: `run_image_check("x", "fast").model == "deepclip_b0_v2_ap"`, `"pro"` → `"deepclip_b5_v2_ap"`
  - `test_image_result_fields`: `ForgeryResult(face_found=True, prob=0.9, artifacts={"face": {"blur": 0.1}}, model="deepclip_b0_v2_ap")`와 같다
  - `test_no_face_result`: 가짜가 `{"prob": 0.5, "artifacts": None}` → `face_found is False`, `prob == 0.5`, `artifacts is None`
  - `test_video_passes_num_frames_and_agg_mode`: 가짜 `predict_video_artifacts`가 받은 인자가 `(path, 7, "vote")`

- [ ] **Step 3: `tests/test_local_tools.py`(회귀)를 쓴다.** `mcp>=2`가 설치된 메인 환경에서만 실행하고 없으면 skip한다.

  - `test_local_tools_keep_path_parameters`: 로컬 도구 `detect_image_forgery`의 입력 properties에 `image_path`, `mode`, `detect_video_forgery`에 `video_path`, `mode`, `num_frames`, `agg_mode`가 있다
  - `test_local_image_tool_result_unchanged`: 가짜 예측기로 도구를 호출하면 `ForgeryResult(..., model="deepclip_b0_v2_ap")`가 나온다
  - (도구 목록/호출 방법은 설치된 `mcp` 2.x API에 맞춘다. 단언은 유지한다.)

- [ ] **Step 4: 실패 확인**

  Run: `pytest tests -v`
  Expected: `test_guards`, `test_checks`는 ImportError/FAIL, `test_local_tools`는 리팩터 전 동작 고정으로 PASS 가능

- [ ] **Step 5: `guards.py`를 구현한다.** 종류 판별은 앞 32바이트의 시그니처만 쓰고, 크기는 `os.path.getsize`, 길이는 `cv2.VideoCapture`의 프레임 수/FPS로 구한다. 오류 메시지에는 한도 값만 넣고 파일 경로는 넣지 않는다.

- [ ] **Step 6: `checks.py`를 구현하고 `server.py`가 이를 호출하게 바꾼다.** 로컬 도구의 시그니처, 설명, 어노테이션은 바꾸지 않는다. `server.py`는 `from deepclip_mcp.checks import run_image_check, run_video_check`로 가져온다.

- [ ] **Step 7: 통과 확인 후 커밋한다**

  Run: `pytest tests -v`
  Expected: 전부 PASS

  ```bash
  git add deepclip_mcp tests pyproject.toml
  git commit -m "♻️ Split the check functions out of the MCP server and add input guards"
  ```

---

### Task 3: Gradio Space 앱 (`deploy/hf-space/`)

**Files:**
- Create: `deploy/hf-space/app.py`, `deploy/hf-space/requirements.txt`, `deploy/hf-space/README.md`
- Test: `deploy/hf-space/tests/test_app.py`, `deploy/hf-space/tests/test_parity.py`

**Interfaces:**
- Consumes: `deepclip_mcp.checks.run_image_check/run_video_check`, `deepclip_mcp.guards.validate_media/validate_num_frames/MediaRejected`, `ForgeryResult.model_dump()`. 파일 입력 컴포넌트, 엔드포인트, 도구 이름은 Task 1의 `spike-notes.md` 결과를 따른다.
- Produces (`app.py`):
  - `detect_image_forgery(file: str, mode: Literal["fast", "pro"] = "fast") -> dict`
  - `detect_video_forgery(file: str, mode: Literal["fast", "pro"] = "fast", num_frames: int = 20, agg_mode: Literal["conf", "mean", "vote"] = "conf") -> dict`
  - `build_demo() -> gr.Blocks`(탭 2개의 최소 UI, 두 함수만 도구로 노출, 그 밖의 이벤트는 `api_visibility="private"`)
  - 두 함수의 docstring은 로컬 도구 설명을 재사용한다("estimate, not proof", `mode`/`agg_mode`/`num_frames` 설명 포함). `Args:` 절이 MCP 파라미터 설명이 된다.

- [ ] **Step 1: `deploy/hf-space/tests/test_app.py`를 쓴다.** 별도 가상환경(`gradio[mcp]` 설치)에서 `deepclip[detect]`와 `pytest`를 설치해 실행한다. 예측기는 `monkeypatch`로 대체한다.

  - `test_image_returns_forgery_result_dict`: PNG 바이트 파일 → 반환 dict가 `ForgeryResult(face_found=True, prob=0.9, artifacts=..., model="deepclip_b0_v2_ap").model_dump()`와 같다
  - `test_pro_mode_returns_b5_model`: `mode="pro"` → `model == "deepclip_b5_v2_ap"`
  - `test_no_face_returns_not_found_not_error`: 가짜가 `{"prob": 0.5, "artifacts": None}` → `face_found is False`, 예외 없음
  - `test_text_file_raises_gradio_error`: 평문 파일 → `gr.Error`
  - `test_video_tool_rejects_image_file`, `test_image_tool_rejects_video_file`: → `gr.Error`
  - `test_num_frames_41_raises_gradio_error`: 비디오 도구에 41 → `gr.Error`(가짜 예측기가 호출되지 않았음을 확인)
  - `test_mcp_tool_names_and_params`: 데모를 `prevent_thread_lock=True, mcp_server=True`로 띄워 도구 목록을 읽는다. 도구 이름 집합이 Task 1 기록의 이름 형식으로 `detect_image_forgery`, `detect_video_forgery` 두 개이고, 이미지 도구 파라미터가 `{file, mode}`, 비디오 도구가 `{file, mode, num_frames, agg_mode}`다(기록된 컴포넌트 이름에 맞춘다).

- [ ] **Step 2: `deploy/hf-space/tests/test_parity.py`를 쓴다**(`DEEPCLIP_PARITY=1`이고 실제 가중치가 있을 때만 실행, 아니면 skip)

  - `test_same_image_same_result_local_and_space_function`: 같은 이미지로 `run_image_check`와 `app.detect_image_forgery`를 호출해 `prob`가 `1e-6` 안에서 같고 `artifacts`가 같다(`fast`, `pro`)

- [ ] **Step 3: 실패 확인**

  Run: `pytest deploy/hf-space/tests -v`(Space용 가상환경)
  Expected: FAIL

- [ ] **Step 4: `app.py`를 구현한다.** 각 함수는 `validate_media`(및 비디오는 `validate_num_frames`) → `run_*_check(...).model_dump()` 순서이고 `MediaRejected`를 `gr.Error(str(e))`로 바꾼다. 모듈 로드 시 `fast` 예측기(`image_predictor("deepclip_b0_v2_ap")`)를 데몬 스레드에서 미리 로드한다(`pro`는 첫 요청 때 로드). `demo.queue(default_concurrency_limit=1, max_size=4)`와 `gr.Blocks(delete_cache=(60, 300))`를 쓰고, `__main__`에서 `demo.launch(mcp_server=True)`를 호출한다.

- [ ] **Step 5: `requirements.txt`와 `README.md`를 쓴다.** `requirements.txt`는 `--extra-index-url https://download.pytorch.org/whl/cpu`, `deepclip[detect]>=1.5.0`, `gradio[mcp]`. `README.md`는 프런트매터(`title: DeepClip MCP`, `sdk: gradio`, `sdk_version: 6.19.0`, `app_file: app.py`, `license: mit`, `short_description`)와 본문(도구 설명, 입력 방법, 한도, "statistical estimate, not proof", 연구·교육 용도 안내).

- [ ] **Step 6: 통과 확인 후 커밋한다**

  Run: `pytest deploy/hf-space/tests -v`
  Expected: PASS(parity는 skip)

  ```bash
  git add deploy
  git commit -m "✨ Add the Gradio Space app that serves DeepClip as a remote MCP tool"
  ```

---

### Task 4: 릴리스, Space 배포, Registry 등록 (바깥에 영향이 가는 단계는 매번 사용자 확인)

**Files:**
- Create: `deploy/smoke_remote.py`
- Modify: `pyproject.toml`(version `1.5.0`), `server.json`(version, `packages[0].version`, `packages[0].runtimeArguments[0].value`를 `1.5.0`으로, 배포 후 `remotes` 추가), `README.md`(Remote 절), `deepclip_mcp/__init__.py` docstring 파일 목록
- 참고: `.claude-plugin/plugin.json`의 로컬 `uvx` 설정은 바꾸지 않는다.

**Interfaces:**
- Produces: `python deploy/smoke_remote.py <mcp_url> --image-url URL --video-url URL [--image-file PATH --video-file PATH]`. `fast`/`pro` × (URL, 업로드) × (이미지, 비디오) 조합을 호출해 조합별 소요 시간과 결과 요약을 출력하고, 하나라도 실패하면 종료 코드 1이다. 호출 방식(MCP 클라이언트, 업로드 값 형식)은 Task 1 기록을 따른다.

- [ ] **Step 1: README "🤖 Use as an MCP Tool" 아래에 "Remote server" 절을 추가한다.** `claude mcp add --transport http deepclip <Gradio MCP URL>`(URL은 배포 후 채움), 입력(공개 URL 또는 업로드), `curl ... /gradio_api/upload` 예시(Task 1 기록의 형식), 한도, 콜드 스타트와 `pro` 지연 안내, 연구·교육 용도 안내. README는 PyPI long_description이므로 링크는 절대 URL로 쓴다.

- [ ] **Step 2: 버전을 1.5.0으로 올리고(`pyproject.toml`, `server.json`) 전체 테스트를 돌린다**

  Run: `pytest tests -v`
  Expected: 전부 PASS

- [ ] **Step 3: 커밋한다**

  ```bash
  git add pyproject.toml server.json README.md deepclip_mcp/__init__.py
  git commit -m "🔖 Bump version 1.4.2 to 1.5.0"
  ```

- [ ] **Step 4: [사용자 확인 필요] main에 push해 PyPI 배포를 시작한다.** `pypi-publish.yml`이 자동으로 배포한다. 확인: `pip index versions deepclip`에 1.5.0이 나온다.

- [ ] **Step 5: [사용자 확인 필요] `deploy/hf-space/`의 `app.py`, `requirements.txt`, `README.md`를 Space `KoreaPeter/deepclip-mcp`에 올린다.** Space가 Running이 되고 빌드 로그에 설치 오류가 없는지 확인한다.

- [ ] **Step 6: `deploy/smoke_remote.py`를 구현해 실행한다**

  Run: `python deploy/smoke_remote.py <mcp_url> --image-url <공개 얼굴 이미지 URL> --video-url <공개 짧은 영상 URL> --image-file <로컬 이미지> --video-file <로컬 영상>`
  Expected: 8개 조합이 모두 통과하고 종료 코드 0. 콜드 스타트 후 첫 응답 시간과 `pro` 비디오 소요 시간(30초 초과 여부)을 기록한다.

- [ ] **Step 7: README의 URL 자리를 실제 값으로 채우고 `server.json`에 `"remotes": [{"type": "streamable-http", "url": "<Gradio MCP URL>"}]`를 추가해 커밋한다.** (pyproject는 건드리지 않으므로 PyPI 재배포는 일어나지 않는다.)

  ```bash
  git add README.md server.json deploy/smoke_remote.py
  git commit -m "📝 Document the remote server and add it to server.json"
  ```

- [ ] **Step 8: [사용자 확인 필요] MCP Registry에 새 버전을 게시한다**(`mcp-publisher publish`, 지난 1.4.2 등록 때와 같은 절차). 게시 후 Registry에서 `io.github.SEOYUNJE/deepclip`의 `remotes`가 보이는지 확인한다.
