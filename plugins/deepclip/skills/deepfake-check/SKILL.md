---
name: deepfake-check
description: Check whether the face in a local image or video is a deepfake (face forgery) with the DeepClip MCP tools, and explain the verdict with the artifacts it found. Use whenever the user asks if a photo, selfie, profile picture, screenshot or video of a person is fake, manipulated, face-swapped, AI-generated or a deepfake - even if they don't say "DeepClip".
---

# Deepfake check with DeepClip

The `deepclip` MCP server gives two tools:

- `detect_image_forgery(image_path, mode)` for an image file
- `detect_video_forgery(video_path, mode, num_frames, agg_mode)` for a video file

Both run locally on the user's machine and take an **absolute path to a local file**. They return
`face_found`, `prob` (probability the face is fake, 0-1), `artifacts` (`{region: {artifact type: probability}}`)
and `model`.

## Steps

1. **Get a local path.** If the user gave a URL or attached nothing, ask for the file path (or download the file
   first if you have a tool for it and the user agrees). Turn relative paths into absolute ones.
2. **Run `fast` first** (the default, DeepClip-B0). For videos keep `num_frames=20`, `agg_mode="conf"` unless the
   user asks otherwise; raise `num_frames` (e.g. 40) for long videos where the face appears only part of the time.
3. **Escalate to `pro`** (DeepClip-B5) when `fast` gives `prob` between about 0.35 and 0.65, or when the user asks
   for the most accurate check. Report both results if they disagree.
4. **Report** using the format below.

The first call of each mode downloads the model weights and loads torch, so it can take a minute. Tell the user
before calling so a pause does not look like a hang.

## Reading the result

- `face_found: false` means **no result**: no face was detected, or the file could not be read. `prob` is then a
  placeholder 0.5 - never present it as "50% fake". Suggest a clearer, front-facing image or a different clip.
- `prob` above 0.5 leans fake, below leans real; the closer to 0 or 1, the more confident the model.
  Rough wording: > 0.85 "likely manipulated", 0.65-0.85 "leans manipulated", 0.35-0.65 "inconclusive",
  0.15-0.35 "leans authentic", < 0.15 "likely authentic".
- `artifacts` explain **why**. Regions: `face`, `eyes`, `nose`, `mouth`. Types: `blur`, `color`, `texture`,
  `structure`, `blend`. Mention the 2-3 highest scores (roughly above 0.5) in plain words, e.g. "blending seams
  around the mouth and unnatural texture on the face". Skip artifacts when the verdict leans authentic.

## Report format

```
Verdict: <likely manipulated / leans manipulated / inconclusive / leans authentic / likely authentic>
Fake probability: <prob, 2 decimals> (<model>)
Main artifacts: <region + type, highest first> | none notable
Note: DeepClip gives a statistical estimate, not proof. It was trained on FaceForensics++ face swaps and
reenactments, so it can miss other kinds of manipulation and can misfire on heavily compressed or low-light media.
```

Always include the note. Never state that a file is definitely real or definitely fake.
