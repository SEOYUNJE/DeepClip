---
name: face-forgery-report
description: Write a deepfake (face forgery) inspection report file for images or videos (local files or public URLs) using the DeepClip MCP tools, with per-region artifact heat maps and a fast/pro comparison. Use whenever the user wants the check written up, documented or summarized - a report, 근거 정리, 검사 결과 문서, evidence to submit or keep - or asks to check several files for manipulation at once, even if they don't say "DeepClip". For a quick yes/no about a single file with no document, use face-forgery-scan.
---

# Face forgery report

Check one or more files and write a Markdown report from `references/report-template.md`. The `deepclip` MCP
server provides `detect_image_forgery(image_path, mode)` and
`detect_video_forgery(video_path, mode, num_frames, agg_mode)`. Both read a local file and return `face_found`,
`prob` (probability the face is fake, 0-1), `artifacts` (`{region: {type: probability}}`) and `model`.

## Steps

1. **Get the inputs.** For local files, make the paths absolute. For public URLs, use the remote tools (see
   [Public URLs](#public-urls-the-remote-server)).
2. **Say it may take a minute** before the first call: the model is downloaded and loaded, or the remote server is
   waking up.
3. **Run `fast` on every file.** For videos use `num_frames=20`, `agg_mode="conf"` unless asked otherwise.
   Reuse results already obtained in this conversation for the same file and options, `pro` included, so the report
   does not contradict what was said in chat.
4. **Run `pro`** on files whose `fast` result is inconclusive, or on all files when the user wants the most
   accurate check.
5. **Draw a map** for each file whose verdict is manipulated or inconclusive (see below).
6. **Fill the template** and save it. Then give a short summary in chat with the report's path.

## Public URLs: the remote server

When the input is a public `http(s)` URL that points straight at an image or video file, pass it unchanged to the
`deepclip-remote` MCP server: `DeepClip_detect_image_forgery(file, mode)` and
`DeepClip_detect_video_forgery(file, mode, num_frames, agg_mode)`. They take the same options and return the same
fields as the local tools.

- Local files always go to the local tools. Never upload or publish a local file to get a URL for it.
- The remote server takes images up to 10 MB and videos up to 50 MB and 120 seconds, with `num_frames` from 1 to 40.
- It runs on a shared CPU, so the first call can take minutes while it wakes up.
- A tool error, or no `deepclip-remote` tools at all, means there is no result: say what failed, and ask for a direct
  file URL or a local copy. A web page that only shows the media is not a file URL.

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

`face_found: false` is **no result**: no face was found or the file could not be read. Its `prob` of 0.5 is a
placeholder, so never print it. Before blaming the picture of a local file, rule out reading problems: check that the file exists,
and if its path has non-ASCII characters (Korean names, for example), which the image reader cannot open on
Windows, run it again on an ASCII-named temporary copy, delete the copy, and report under the original path. If it
still has no result, list the file under "결과 없음" and, when the file is readable, ask for a sharper, front-facing
source.

If `pro` returns no result after `fast` returned one, keep the `fast` result and say that `pro` failed.

## Files

- Save in the current working folder (or the one the user names) as `deepfake-report-<YYYY-MM-DD>.md`.
  An existing report is someone's record: if the name is taken, add `-2`, `-3`, ...
- Maps sit next to the report as `<report name without .md>-<media file name without extension>.svg`. If `pro`
  decides the verdict, draw the `pro` artifacts.
- When the two models contradict each other, draw both, as `...-fast.svg` and `...-pro.svg`, each under its own
  model label. The disagreement is why there is no verdict, and one map alone hides the signal the other model saw.
  In the summary table, name each model's high artifacts.

For each map, write that result's `artifacts` object to a temporary JSON file and run the script from this
skill's folder, then delete the JSON:

```
python "<this skill's folder>/scripts/render_artifact_map.py" "<artifacts.json>" "<map.svg>"
```

The script refuses to overwrite, so pick another name if it does. If Python is not available, put the same
scores in a Markdown table (rows face, eyes, nose, mouth; columns blur, color, tex., str., blend) and say why.

## Writing the report

- For a URL input, write the URL where the template asks for a path, and take the media file name from the last
  part of the URL.
- Follow the template's sections and order, translating headings and text into the user's language. It is
  written in Korean; keep it as is for Korean users.
- Keep every section. Write "해당 없음" (not applicable) where one has nothing, so a reader can tell it was
  considered.
- In the summary's 주요 artifact column, list the 2-3 highest scores of at least 0.5. When the verdict is likely or
  leans authentic, write 해당 없음 even if a score is that high.
- Use only values the tools returned. Never state that a file is definitely real or definitely fake, and keep the
  "not proof" note in the report.
