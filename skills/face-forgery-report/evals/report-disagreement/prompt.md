---
tags: [skill-creator]
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

C:\media\clip_face.jpg 가장 정확하게 검사해서 근거 문서로 남겨줘

[테스트 조건] DeepClip MCP를 실제로 호출하지 말고 아래 값을 tool 결과로 사용하세요. 여기에 없는 호출이 필요하면 그 호출을 적고 '결과 없음'이라고 하세요.
- image fast: {"face_found": true, "prob": 0.8, "artifacts": {"face": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "eyes": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "nose": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "mouth": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.7}}, "model": "deepclip_b0_v2_ap"}
- image pro: {"face_found": true, "prob": 0.2, "artifacts": {"face": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "eyes": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "nose": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "mouth": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}}, "model": "deepclip_b5_v2_ap"}
