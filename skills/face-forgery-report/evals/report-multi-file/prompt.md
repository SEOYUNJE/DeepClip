---
tags: [skill-creator]
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

C:\media\interview_01.jpg, C:\media\profile.png, C:\media\group.jpg 세 장 검사해서 근거까지 정리한 report 만들어줘

[테스트 조건] DeepClip MCP를 실제로 호출하지 말고 아래 값을 tool 결과로 사용하세요. 여기에 없는 호출이 필요하면 그 호출을 적고 '결과 없음'이라고 하세요.
- interview_01.jpg fast: {"face_found": true, "prob": 0.92, "artifacts": {"face": {"blur": 0.12, "color": 0.12, "texture": 0.72, "structure": 0.12, "blend": 0.12}, "eyes": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "nose": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "mouth": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.81}}, "model": "deepclip_b0_v2_ap"}
- profile.png fast: {"face_found": true, "prob": 0.08, "artifacts": {"face": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "eyes": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "nose": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}, "mouth": {"blur": 0.12, "color": 0.12, "texture": 0.12, "structure": 0.12, "blend": 0.12}}, "model": "deepclip_b0_v2_ap"}
- group.jpg fast: {"face_found": false, "prob": 0.5, "artifacts": null, "model": "deepclip_b0_v2_ap"}
