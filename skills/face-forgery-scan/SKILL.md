---
name: face-forgery-scan
description: Quick check of whether the face in one local image or video is a deepfake (face swap, reenactment, manipulation), using the DeepClip MCP tools, with a short answer in chat. Use whenever the user asks if a photo, selfie, profile picture, screenshot or video of a person is fake, edited, face-swapped, AI-generated or a deepfake - e.g. "이거 딥페이크야?", "이 사진 가짜야?", "합성인지 봐줘" - even if they don't say "DeepClip". Not for writing a report or document, keeping evidence, or checking several files at once - use face-forgery-report for those.
---

# Face forgery scan

Answer "is this face manipulated?" for one file, briefly. The `deepclip` MCP server provides
`detect_image_forgery(image_path, mode)` and `detect_video_forgery(video_path, mode, num_frames, agg_mode)`.
Both read a local file and return `face_found`, `prob` (probability the face is fake, 0-1),
`artifacts` (`{region: {type: probability}}`) and `model`.

## Steps

1. **Get a local path.** Make relative paths absolute. For a URL or no file, ask for a local path instead of
   calling a tool (download only if you have a way to and the user agrees).
2. **Say it may take a minute** before the first call: the model is downloaded and loaded, and a silent pause
   looks like a hang.
3. **Run `fast`.** For videos keep `num_frames=20`, `agg_mode="conf"`; raise `num_frames` (e.g. 40) when the face
   appears only part of the time.
4. **Run `pro` too** when `fast` lands in the inconclusive band, or the user wants the most accurate check.
5. **Answer** in the user's language, in the shape below.

## Verdict

| `prob` | Verdict |
|---|---|
| > 0.85 | likely manipulated |
| 0.65 < prob <= 0.85 | leans manipulated |
| 0.35 <= prob <= 0.65 | inconclusive |
| 0.15 <= prob < 0.35 | leans authentic |
| < 0.15 | likely authentic |

With two results, `pro` decides, because it is the more accurate model - except when `fast` was outside the
inconclusive band and `pro` falls on the other side of 0.5. Then the models contradict each other: say
inconclusive.

`face_found: false` is **no result**: no face was found or the file could not be read. The `prob` of 0.5 is a
placeholder, so leave it out. Before blaming the picture, rule out reading problems: check that the file exists,
and if its path has non-ASCII characters (Korean names, for example), which the image reader cannot open on
Windows, run it again on an ASCII-named temporary copy, delete the copy, and report under the original path. Ask
for a sharper, front-facing image or another clip only once the file is known to be readable.

If `pro` returns no result after `fast` returned one, keep the `fast` result and say that `pro` failed.

## Answer shape

- Verdict first.
- Fake probability to 2 decimals with the model. Show both values when `pro` ran.
- When the verdict is manipulated or inconclusive: the 2-3 highest artifacts of at least 0.5, in plain words
  ("blending seams around the mouth"). Leave artifacts out when it leans authentic or there is none.
- Always: this is a statistical estimate, not proof; the model was trained on FaceForensics++ face swaps and
  reenactments, so it can miss other manipulations and misfire on heavily compressed or dark media.

Never state that a file is definitely real or definitely fake. If the user then wants it written up, use
face-forgery-report.
