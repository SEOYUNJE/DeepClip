---
tags: [skill-creator]
max_turns: 20
timeout_seconds: 600
allowed_tools: [Read, Glob, Grep, Skill, Write, Edit, Bash]
---

C:\media\night.jpg 이 사람 가짜인지 확인해줄래

[테스트 조건] DeepClip MCP를 실제로 호출하지 말고 아래 값을 tool 결과로 사용하세요. 여기에 없는 호출이 필요하면 그 호출을 적고 '결과 없음'이라고 하세요.
- image fast: {"face_found": false, "prob": 0.5, "artifacts": null, "model": "deepclip_b0_v2_ap"}
