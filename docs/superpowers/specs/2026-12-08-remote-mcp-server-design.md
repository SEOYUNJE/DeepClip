# DeepClip 원격 MCP 서버 설계 (A안: Gradio Space)

작성일: 2026-12-08 · 상태: 승인 대기 (B안에서 A안으로 개정)

## 개정 이유

처음에는 Docker Space + 공식 `mcp` SDK(B안)로 설계했다. 사용자의 HF 계정에서는 Gradio SDK와 static SDK만 새 Space로 만들 수 있고 Docker SDK는 쓸 수 없어서(사용자 확인), Gradio의 내장 MCP(`launch(mcp_server=True)`)를 쓰는 A안으로 바꾼다. B안은 구조화된 스키마와 직접 만든 보안 계층을 줄 수 있었지만, A안은 그 일부를 포기하는 대신 구현이 훨씬 작다.

## 1. 의도와 이유

로컬 `deepclip-mcp`(stdio)는 사용자 PC에 `uv`와 PyTorch(수 GB)를 설치해야 하고 로컬 파일의 절대 경로만 받는다. 원격 MCP 서버는 설치 없이 URL 하나로 DeepClip을 쓰게 한다. 로컬과 **같은 도구 이름, 같은 `mode`(`fast`/`pro`), `num_frames`, `agg_mode`, 같은 결과 필드, 같은 가중치**를 유지하되, 입력은 로컬 경로 대신 **공개 URL 또는 업로드한 파일**로 받는다. 사용 주체는 Claude 같은 AI 에이전트다.

## 2. 목표 / 비목표 / 안티 목표

**목표**
- G1. Gradio MCP 엔드포인트로 접속 가능한 원격 서버. 도구는 `detect_image_forgery`, `detect_video_forgery`.
- G2. 입력은 파일 입력 1개(공개 URL 또는 Gradio 업로드 경로).
- G3. `mode`는 `fast`(B0)/`pro`(B5) 선택. 결과 필드는 로컬 `ForgeryResult`와 같다(`face_found`, `prob`, `artifacts`, `model`).
- G4. 로컬과 원격이 같은 코드(`deepclip_mcp`의 검사 함수)와 같은 가중치(`deepclip_b0_v2_ap`, `deepclip_b5_v2_ap`)를 쓴다.
- G5. MCP Registry에 remote로 등록하고 README에 사용법을 추가한다.

**비목표**
- 기존 Gradio Space(`KoreaPeter/deepclip`)와 로컬 stdio 서버의 동작은 바꾸지 않는다.
- 계정, 결제, 영구 저장소, 직접 만든 요청 제한이나 SSRF 필터(Gradio 내장 기능에 맡긴다).
- GPU 호스팅.

**안티 목표**
- 로컬과 원격에서 같은 이미지의 결과가 달라진다.
- 제한을 넘는 파일(크기, 길이, 프레임 수)이 추론까지 도달한다.
- 원격 코드를 위해 로컬 패키지의 기본 의존성이나 로컬 도구 동작이 바뀐다.

## 3. 제약

- 새 Space는 Gradio SDK, 무료 CPU. `pro`(B5)는 CPU에서 느리다. 클라이언트는 약 30초 응답을 기대한다.
- 무료 Space는 유휴 시 잠들고, 재시작하면 디스크가 비워져 가중치를 다시 받는다(GitHub Releases, 공개).
- **의존성 충돌 가능성**: Space의 `gradio[mcp]`가 요구하는 `mcp` 버전과 로컬 서버의 `mcp>=2.0.0,<3.0.0`이 맞지 않을 수 있다. 그래서 Space가 쓰는 코드(`checks.py`, `guards.py`)는 `mcp` SDK를 임포트하지 않는다.
- Hub 모델 카드는 FaceForensics++ 약관(비상업적 연구·교육)을 요구한다. 가중치는 GitHub Releases에도 공개되어 있어 기술적으로는 막히지 않지만 README와 Space 설명에 같은 용도 안내를 넣는다.
- Gradio 업로드 캐시(`/tmp/gradio`)는 요청 직후 바로 지워지지 않는다. `delete_cache=(60, 300)`으로 5분 안에 지운다. 이 한도는 직접 만든 즉시 삭제보다 약하다.

## 4. 접근 방식

| 방식 | 결과 |
|---|---|
| B. Docker Space + 공식 `mcp` SDK | 사용자 계정에서 Docker SDK를 쓸 수 없어 불가. 철회 |
| **A. 새 Gradio Space + `launch(mcp_server=True)`** | **선택.** 업로드, 큐, MCP 엔드포인트를 Gradio가 제공 |
| C. Gradio SDK Space의 `app.py`에서 FastAPI와 공식 MCP SDK를 직접 실행 | A의 URL 입력 시험이 실패할 때의 대안. 시험 전에는 만들지 않는다 |

기존 Space `KoreaPeter/deepclip`에 합치지 않고 새 Space `KoreaPeter/deepclip-mcp`를 만드는 이유: 기존 Space는 Hub의 gated b5(다른 가중치)를 쓰는 데모이고, 합치면 가중치가 로컬과 달라지며 데모가 위험해진다.

## 5. 설계

### 5.1 구성

```
MCP 클라이언트 ── Gradio MCP 엔드포인트(streamable HTTP) ─┐
HTTP 클라이언트 ── /gradio_api/upload ──────────────────────┤  Gradio Space (deepclip-mcp)
                                                            │   app.py: 두 함수 + 최소 UI(탭 2개)
                                                            │   └─ deepclip_mcp.checks / guards
                                                            └─ predictors (lru_cache, fast 선로드 · pro 지연 로드)
```

### 5.2 이 저장소의 변경 (`deepclip_mcp/`)

- `checks.py`(새): `run_image_check(path, mode) -> ForgeryResult`, `run_video_check(path, mode, num_frames, agg_mode) -> ForgeryResult`. 지금 `server.py`에 있는 본문을 옮긴다(stdout을 stderr로 돌리는 처리 포함). `mcp` SDK를 임포트하지 않는다.
- `guards.py`(새): 크기·종류·길이 검사. `mcp` SDK를 임포트하지 않는다.
- `server.py`: 로컬 도구가 `checks`의 함수를 호출하도록만 바꾼다. 로컬 도구의 이름, 파라미터, 설명, 동작은 그대로다.
- `schemas.py`, `predictors.py`는 수정하지 않는다.
- `pyproject.toml`: 버전 1.5.0. 기본 의존성과 extra `mcp`는 건드리지 않는다.

### 5.3 Space 앱 (`deploy/hf-space/`)

- `app.py`: 함수 `detect_image_forgery(file, mode)`와 `detect_video_forgery(file, mode, num_frames, agg_mode)`를 만들고, 각각 `guards`로 검증한 뒤 `checks`를 호출해 `ForgeryResult.model_dump()`를 반환한다. 검증 실패는 `gr.Error`로 바꾼다. Gradio의 API 이름(`api_name`)을 도구 이름과 같게 둔다. 그 밖의 이벤트는 `api_visibility="private"`.
- 파일 입력 컴포넌트 하나가 URL과 업로드를 모두 받는다. 어떤 컴포넌트(`gr.File`/`gr.Image`/`gr.Video`)가 MCP에서 URL을 받는지는 시험으로 정한다.
- `demo.queue(default_concurrency_limit=1, max_size=4)`, `gr.Blocks(delete_cache=(60, 300))`. 시작 시 `fast` 모델을 백그라운드 스레드에서 미리 로드한다.
- `requirements.txt`: `--extra-index-url https://download.pytorch.org/whl/cpu`, `deepclip[detect]>=1.5.0`, `gradio[mcp]`. `README.md`: `sdk: gradio`, `sdk_version: 6.19.0`, `app_file: app.py`, `license: mit`, 짧은 설명.
- 한도: 이미지 10MB, 비디오 50MB·120초, `num_frames` 최대 40(함수 안에서 검증).

### 5.4 등록과 문서

- `server.json`: `remotes: [{type: "streamable-http", url: "<Space의 Gradio MCP URL>"}]` 추가(경로는 시험으로 확정), 버전 1.5.0. 기존 `packages`(PyPI)는 유지.
- `.claude-plugin/plugin.json`: 로컬 설정 유지. 원격은 README에서 `claude mcp add --transport http ...`로 안내.
- README "Use as an MCP Tool" 아래에 "Remote server" 절: 사용법, 업로드 예시, 한도, 콜드 스타트 안내, 연구·교육 용도 안내.

## 6. 검증

- 단위 테스트(메인 환경, `deepclip[mcp]`): `guards`(크기, 종류, 길이, 프레임 수), `checks`(모델 매핑, 얼굴 없음), 로컬 도구 회귀, `mcp` 없이 임포트되는지.
- Space 앱 테스트(별도 가상환경, `gradio[mcp]`): 함수 직접 호출, 검증 오류 변환, MCP 도구 스키마의 이름과 파라미터.
- 동일성: 같은 이미지로 로컬 `run_image_check`와 원격 도구의 `prob`, `artifacts`가 같다(실제 가중치, 선택 실행).
- 배포 후: fast/pro × URL/업로드 × 이미지/비디오 스모크 테스트와 콜드 스타트 시간 측정.

## 7. 빌더에게 맡기는 것

- 함수와 변수 이름, 오류 메시지 문구, UI 레이아웃.
- 시험 결과에 따른 컴포넌트 선택과 MCP 경로.

## 8. 설계자의 판단(검토 요청)

1. 새 Space 이름 `KoreaPeter/deepclip-mcp`, 기존 데모 Space는 유지.
2. 입력은 로컬의 `*_path` 대신 파일 입력 1개. `image_url`/`upload_id` 분리는 하지 않는다.
3. 결과는 구조화 스키마 대신 JSON(`ForgeryResult.model_dump()`)이다.
4. 무인증 공개. 요청 제한은 Gradio 큐(동시 1건, 대기 4건)뿐이다.
5. 한도: 이미지 10MB, 비디오 50MB·120초, `num_frames` 40.
6. 가중치는 Hub gated 모델이 아니라 GitHub Releases의 `_v2_ap`(로컬과 동일).
7. 업로드 캐시는 5분 안에 삭제(즉시 삭제가 아님).

## 9. 알려진 위험

- Gradio MCP가 URL 문자열을 파일 입력으로 받는지, 엔드포인트 경로, 도구 이름 형식은 아직 시험하지 않았다. 계획 Task 1에서 가장 먼저 확인하고, 안 되면 C안으로 돌아갈지 사용자와 다시 정한다.
- 무료 CPU에서 `pro` 비디오 분석은 클라이언트 타임아웃을 넘길 수 있다.
- Space가 잠들면 첫 호출이 실패할 수 있다.
- 약관 관점: 공개 엔드포인트 운영 전 FaceForensics++ 약관 적합성은 운영자(저자)가 판단한다.

## 10. 개정 2: 기존 Space 활용 (2026-12-08)

**이유**: 새 Space `KoreaPeter/deepclip-mcp`(Gradio, 공개) 생성이 HF에서 거절되었다. 응답: "Static Spaces are free for everyone, but hosting Gradio and Docker Spaces on free cpu-basic requires a PRO subscription." 사용자(저자)가 "기존 Space 활용"을 선택했다.

이 절은 4절(접근 방식)의 새 Space 결정, 5.3의 새 Space 항목, 8절 1번을 대체한다. 나머지(입력은 `gr.File` 하나로 URL 또는 업로드, 한도, 도구 이름, 결과 필드, `checks`/`guards` 분리)는 그대로다.

- **대상**: 기존 Space `KoreaPeter/deepclip`(Gradio 6.19.0, Python 3.13, CPU)에 MCP 도구 두 개를 추가한다. 새 Space는 만들지 않는다.
- **저장소에 소스 보관**: Space의 `app.py`를 `deploy/hf-space/app.py`로 가져와 버전 관리한다. 도구는 `deploy/hf-space/mcp_tools.py`에 두고, `app.py`는 `register_mcp_tools(demo)` 호출, `delete_cache=(60, 300)`, `launch(mcp_server=True)`만 추가한다. 기존 데모의 UI, `analyze` API, Hub b5 파이프라인 동작은 바꾸지 않는다.
- **가중치**: 데모는 Hub의 gated `deepclip_b5`(transformers 파이프라인, `HF_TOKEN`)를 계속 쓰고, MCP 도구는 `deepclip_mcp.checks`로 GitHub Releases의 `_v2_ap` 가중치(로컬과 동일)를 쓴다. 한 프로세스에 둘 다 올라간다(무료 CPU 16GB 안에서 허용 가능하다고 보지만 배포 후 확인한다).
- **requirements**: 기존 줄에서 `deepclip[detect]>=1.1.0`을 `>=1.5.0`으로 바꾸고 `gradio[mcp]==6.19.0`을 더한다. 그래서 PyPI 1.5.0 배포가 Space 수정보다 먼저다.
- **MCP 엔드포인트(확인 필요)**: `https://koreapeter-deepclip.hf.space/gradio_api/mcp/`.
- **위험과 완화**: 공개 데모(좋아요 3개)를 수정하는 일이다. 올리기 전에 Space의 현재 HEAD와 원본 파일을 백업하고, 올린 직후 기존 데모가 동작하는지 확인하며, 깨지면 백업으로 즉시 되돌린다. 기존 `analyze` 이벤트가 MCP 도구로 노출되는지는 실제로 확인해 정한다(계획 Task 4).
- **Task 1의 원격 확인**(Space 접두사, `upload_file_to_gradio`, 호스트 형태)은 이 Space에 배포한 뒤 수행한다(계획 Task 5).
