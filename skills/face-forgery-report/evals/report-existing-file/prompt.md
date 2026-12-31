---
tags: [skill-creator]
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

C:\media\meeting.mp4 영상 검사 결과를 문서로 정리해줘. 작업 폴더에 저장해줘

[테스트 조건] DeepClip MCP를 실제로 호출하지 말고 아래 값을 tool 결과로 사용하세요. 여기에 없는 호출이 필요하면 그 호출을 적고 '결과 없음'이라고 하세요.
- video fast (num_frames=20, agg_mode=conf): {"face_found": true, "prob": 0.1, "artifacts": {"face": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "eyes": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "nose": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "mouth": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}}, "model": "deepclip_b0_v2_ap"}

Input files: deepfake-report-2026-12-31.md
