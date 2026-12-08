import html
import os

import gradio as gr
from transformers import pipeline

from deepclip.data.text.template import (
    REAL_TEXT,
    REGION_PHRASES,
    REGIONS,
    TYPE_PHRASES,
    TYPES,
)
from mcp_tools import register_mcp_tools, start_preload

MODEL_ID = "KoreaPeter/deepclip_b5"
VIDEO_EXTS = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
NUM_FRAMES = 20
AGG_MODES = ["conf", "mean", "vote"]
TOP_K = 5
N_DESC = 3  # artifacts used in the text description
FAKE_T, UNSURE_T = 0.7, 0.4  # verdict thresholds on the fake probability
EXAMPLES = ["example1.jpg", "example2.jpg"]

# one color per region (evidence rows, matrix row labels)
REGION_COLORS = {
    "face": "#5AA9F5",
    "eyes": "#A594FF",
    "nose": "#2CC7A8",
    "mouth": "#FF7FA6",
}
VERDICT_COLORS = {"fake": "#FF4D5E", "unsure": "#FFC23D", "real": "#2BD38A"}

_cache: dict = {}


def _is_video(path: str) -> bool:
    return os.path.splitext(path)[1].lower() in VIDEO_EXTS


def _get_pipeline(kind: str):
    if kind not in _cache:
        _cache[kind] = pipeline(
            f"{kind}-classification",
            model=MODEL_ID,
            trust_remote_code=True,
            device="cpu",
            token=os.environ.get(
                "HF_TOKEN"
            ),  # owner's read token (Space secret) for the gated model
        )
    return _cache[kind]


def _band(p: float) -> str:
    if p >= FAKE_T:
        return "fake"
    if p >= UNSURE_T:
        return "unsure"
    return "real"


# ── Report rendering ─────────────────────────────────────────────────────────
def _join(items: list) -> str:
    if len(items) <= 2:
        return " and ".join(items)
    return ", ".join(items[:-1]) + ", and " + items[-1]


def _section(num: str, title: str, body: str, aside: str = "") -> str:
    aside = f'<span class="rp-sec-a">{aside}</span>' if aside else ""
    return (
        f'<div class="rp-sec"><div class="rp-sec-h"><span><b>{num}</b>{title}</span>{aside}</div>'
        f"{body}</div>"
    )


def _shell(meta: str, body: str) -> str:
    return (
        '<div class="rp">'
        f'<div class="rp-top"><span>DEEPCLIP · FORENSIC REPORT</span><span>{meta}</span></div>'
        f"{body}</div>"
    )


def _message(title: str, body: str, extra: str = "") -> str:
    return _shell(
        "deepclip_b5",
        f'<div class="rp-msg"><div class="rp-msg-t">{title}</div>'
        f'<div class="rp-msg-b">{html.escape(body)}</div>{extra}</div>',
    )


def _analyzing(kind: str, num_frames: int) -> str:
    what = (
        f"Sampling {num_frames} frames, detecting faces and scoring each one."
        if kind == "video"
        else "Detecting the face and scoring 21 captions."
    )
    return _message(
        "Analyzing…",
        what + " The first run also loads the model, so it can take a little longer.",
        '<div class="rp-scan"><div></div></div>',
    )


VERDICT_NOTE = {
    "fake": "Strong forgery cues. The face is most likely manipulated.",
    "unsure": "Mixed cues. Check the evidence below before drawing a conclusion.",
    "real": "No strong forgery cues. The face is most likely authentic.",
}


def _stamp(fake: float) -> str:
    cls = _band(fake)
    word = {"fake": "FAKE", "unsure": "UNCERTAIN", "real": "REAL"}[cls]
    pct = 1 - fake if cls == "real" else fake
    return f"""
<div class="rp-verdict rp-{cls}">
  <div class="rp-stamp">{word}<span>{pct * 100:.1f}%</span></div>
  <div class="rp-meter-wrap">
    <div class="rp-meter">
      <em style="left:{UNSURE_T * 100:.0f}%"></em><em style="left:{FAKE_T * 100:.0f}%"></em>
      <div style="left:{fake * 100:.1f}%"></div>
    </div>
    <div class="rp-axis"><span>REAL</span><span>fake probability {fake * 100:.1f}%</span><span>FAKE</span></div>
  </div>
</div>
<p class="rp-note">{VERDICT_NOTE[cls]}</p>"""


def _caption(fake: float, ranked: list) -> str:
    """Top caption in the same form the model was trained on."""
    if fake < UNSURE_T:
        text = REAL_TEXT
    else:
        (region, type_), _ = ranked[0]
        text = f"a photo of a fake face with {TYPE_PHRASES[type_]} in {REGION_PHRASES[region]}."
    return f'<blockquote class="rp-quote">“{text}”</blockquote>'


def _description(fake: float, ranked: list, is_video: bool) -> str:
    phrases = _join(
        [
            f'<span class="rp-hl" style="--c:{REGION_COLORS[region]}">'
            f"{TYPE_PHRASES[type_]} in {REGION_PHRASES[region]}</span> "
            f'<span class="rp-pill">{score * 100:.1f}%</span>'
            for (region, type_), score in ranked[:N_DESC]
        ]
    )
    subject = "This video" if is_video else "This face"
    band = _band(fake)
    if band == "fake":
        sentence = f"{subject} shows {phrases}."
    elif band == "unsure":
        sentence = f"{subject} may show {phrases}."
    else:
        sentence = f"{subject} shows only weak artifact cues: {phrases}."
    return f'<p class="rp-desc">{sentence}</p>'


def _evidence(ranked: list) -> str:
    rows = []
    for i, ((region, type_), score) in enumerate(ranked[:TOP_K], 1):
        color = REGION_COLORS[region]
        rows.append(
            f'<div class="rp-ev"><span class="rp-ev-n">{i:02d}</span>'
            f'<span class="rp-ev-l"><i style="background:{color}"></i>{region} · {type_}</span>'
            f'<span class="rp-ev-t"><b style="width:{score * 100:.1f}%;background:{color}"></b></span>'
            f'<span class="rp-ev-v">{score * 100:.1f}%</span></div>'
        )
    return "".join(rows)


def _matrix(artifacts: dict, ranked: list) -> str:
    top = {pair: i for i, (pair, _) in enumerate(ranked[:N_DESC], 1)}
    head = "".join(f"<th>{t}</th>" for t in TYPES)
    body = []
    for region in REGIONS:
        cells = []
        for type_ in TYPES:
            s = artifacts[region][type_]
            rank = top.get((region, type_))
            ring = " rp-top3" if rank else ""
            badge = f"<sup>{rank}</sup>" if rank else ""
            ink = "#1E1E21" if s > 0.5 else "#F4F4F6"
            cells.append(
                f'<td class="rp-cell{ring}" style="background:rgba(232,232,236,{0.06 + 0.94 * s:.3f});'
                f'color:{ink}" title="{region} · {type_}: {s * 100:.1f}%">{badge}{s * 100:.0f}</td>'
            )
        body.append(
            f'<tr><th class="rp-rh"><i style="background:{REGION_COLORS[region]}"></i>{region}</th>'
            f"{''.join(cells)}</tr>"
        )
    legend = (
        '<div class="rp-legend"><span>0</span><div class="rp-legend-bar"></div><span>100</span>'
        f'<span class="rp-legend-k"><i></i>top-{N_DESC} in the description</span></div>'
    )
    return (
        f'<div class="rp-mx-wrap"><table class="rp-mx"><tr><th></th>{head}</tr>{"".join(body)}</table></div>'
        + legend
    )


def _timeline(frames: list, fake: float, agg_mode: str) -> str:
    """Per-frame fake probability as an SVG bar chart (sampled frames, in time order)."""
    n = len(frames)
    w, h = 600, 120
    slot = w / n
    gap = min(4.0, slot * 0.25)
    bars = []
    for i, p in enumerate(frames):
        bh = max(2.0, p * h)
        bars.append(
            f'<rect x="{i * slot + gap / 2:.1f}" y="{h - bh:.1f}" width="{slot - gap:.1f}" height="{bh:.1f}" '
            f'rx="2" fill="{VERDICT_COLORS[_band(p)]}"><title>frame {i + 1}: {p * 100:.1f}%</title></rect>'
        )
    guides = "".join(
        f'<line x1="0" x2="{w}" y1="{h - t * h:.1f}" y2="{h - t * h:.1f}" class="rp-tl-g"/>'
        for t in (UNSURE_T, FAKE_T)
    )
    agg = f'<line x1="0" x2="{w}" y1="{h - fake * h:.1f}" y2="{h - fake * h:.1f}" class="rp-tl-agg"/>'
    n_fake = sum(p >= FAKE_T for p in frames)
    peak = max(range(n), key=lambda i: frames[i])
    stats = (
        f'<div class="rp-tl-s"><span><b>{n_fake}</b> / {n} frames ≥ {FAKE_T * 100:.0f}%</span>'
        f"<span>peak <b>{frames[peak] * 100:.1f}%</b> at frame {peak + 1}</span>"
        f'<span><i class="rp-tl-k"></i>video score ({agg_mode}) {fake * 100:.1f}%</span></div>'
    )
    svg = (
        f'<svg class="rp-tl" viewBox="0 0 {w} {h}" preserveAspectRatio="none" role="img" '
        f'aria-label="Fake probability per sampled frame">{guides}{"".join(bars)}{agg}</svg>'
    )
    axis = f'<div class="rp-axis"><span>frame 1</span><span>sampled frames in time order</span><span>frame {n}</span></div>'
    return svg + axis + stats


def render_report(
    fake: float,
    ranked: list,
    artifacts: dict,
    frames: list | None = None,
    agg_mode: str = "conf",
) -> str:
    is_video = frames is not None
    meta = f"deepclip_b5 · {'video · ' + str(len(frames)) + ' frames' if is_video else 'image'}"
    sections = [
        ("CLIP CAPTION", _caption(fake, ranked), ""),
        ("TEXT DESCRIPTION", _description(fake, ranked, is_video), ""),
    ]
    if is_video:
        sections.append(
            (
                "FRAME TIMELINE",
                _timeline(frames, fake, agg_mode),
                "hover a bar for its score",
            )
        )
    sections += [
        (f"TOP-{TOP_K} EVIDENCE", _evidence(ranked), ""),
        ("REGION × ARTIFACT MATRIX", _matrix(artifacts, ranked), "scores in %"),
    ]
    body = _stamp(fake) + "".join(
        _section(f"{i:02d}", title, content, aside)
        for i, (title, content, aside) in enumerate(sections, 1)
    )
    body += (
        '<div class="rp-foot">The caption is the closest of the 20 training captions. '
        f"Verdict bands: real &lt; {UNSURE_T * 100:.0f}% ≤ uncertain &lt; {FAKE_T * 100:.0f}% ≤ fake.</div>"
    )
    return _shell(meta, body)


IDLE = _message(
    "Awaiting evidence",
    "Upload an image or a video, or pick an example. The analysis starts automatically.",
    '<div class="rp-chips"><span>JPG · PNG · WEBP</span><span>MP4 · MOV · AVI · MKV · WEBM</span>'
    "<span>one clearly visible face works best</span></div>",
)


# ── Inference ────────────────────────────────────────────────────────────────
def predict(path: str | None, num_frames: int = NUM_FRAMES, agg_mode: str = "conf"):
    """Yields (report HTML, raw JSON): an 'Analyzing…' card first, then the result."""
    if path is None:
        yield IDLE, None
        return

    kind = "video" if _is_video(path) else "image"
    num_frames = int(num_frames)
    yield _analyzing(kind, num_frames), None

    try:
        pipe = _get_pipeline(kind)
        if kind == "video":
            results = pipe(
                path,
                num_frames=num_frames,
                agg_mode=agg_mode,
                return_artifacts=True,
                return_frame_scores=True,
            )
        else:
            results = pipe(path, return_artifacts=True)
    except Exception as e:  # noqa: BLE001 - any model/IO failure is shown on the report card
        yield _message("Error", str(e)), None
        return

    if results[0].get("label") == "no_face_detected":
        yield (
            _message("No face detected", "Use a file with a clearly visible face."),
            None,
        )
        return

    scores = {r["label"]: r["score"] for r in results if "label" in r}
    artifacts = next(r["artifacts"] for r in results if "artifacts" in r)
    frames = next((r["frame_scores"] for r in results if "frame_scores" in r), None)

    fake = float(scores["fake"])
    ranked = sorted(
        (
            ((region, type_), score)
            for region, types in artifacts.items()
            for type_, score in types.items()
        ),
        key=lambda x: x[1],
        reverse=True,
    )
    raw = {
        "file": os.path.basename(path),
        "kind": kind,
        "fake_probability": round(fake, 4),
        "verdict": _band(fake),
        "top_artifacts": [
            {"region": r, "type": t, "score": round(s, 4)}
            for (r, t), s in ranked[:TOP_K]
        ],
        "artifacts": artifacts,
    }
    if frames is not None:
        raw.update(agg_mode=agg_mode, frame_scores=frames)
    yield render_report(fake, ranked, artifacts, frames, agg_mode), raw


def show_preview(path: str | None):
    """Shows the uploaded file and the video-only options."""
    if path is None:
        return (
            gr.Image(value=None, visible=False),
            gr.Video(value=None, visible=False),
            gr.Group(visible=False),
        )
    if _is_video(path):
        return (
            gr.Image(value=None, visible=False),
            gr.Video(value=path, visible=True),
            gr.Group(visible=True),
        )
    return (
        gr.Image(value=path, visible=True),
        gr.Video(value=None, visible=False),
        gr.Group(visible=False),
    )


# ── Look ─────────────────────────────────────────────────────────────────────
# Gray palette: #2A2A2D / #353538 / #444448, borders #58585E, accent #C4C4CA, text #F4F4F6
_colors = {
    "body_background_fill": "#2A2A2D",
    "body_text_color": "#F4F4F6",
    "body_text_color_subdued": "#B4B4BA",
    "block_background_fill": "#353538",
    "block_border_color": "#58585E",
    "block_label_background_fill": "#4A4A4F",
    "block_label_text_color": "#FFFFFF",
    "block_title_text_color": "#F4F4F6",
    "border_color_primary": "#58585E",
    "input_background_fill": "#2A2A2D",
    "background_fill_secondary": "#2A2A2D",
    "color_accent": "#C4C4CA",
    "color_accent_soft": "#444448",
    "button_secondary_background_fill": "#444448",
    "button_secondary_background_fill_hover": "#5C5C62",
    "button_secondary_text_color": "#F4F4F6",
    "button_primary_background_fill": "#E8E8EC",
    "button_primary_background_fill_hover": "#FFFFFF",
    "button_primary_text_color": "#1E1E21",
    "slider_color": "#E8E8EC",
    "checkbox_label_background_fill_selected": "#5C5C62",
    "code_background_fill": "#444448",
    "table_odd_background_fill": "#444448",
    "table_even_background_fill": "#353538",
    "link_text_color": "#DCDCE0",
}
THEME = gr.themes.Base(
    primary_hue="gray",
    neutral_hue="gray",
    font=gr.themes.GoogleFont("Inter"),
    font_mono=gr.themes.GoogleFont("JetBrains Mono"),
)
# same colors in light and dark mode (only for the variables that have a _dark variant)
THEME.set(
    **_colors,
    **{f"{k}_dark": v for k, v in _colors.items() if hasattr(THEME, f"{k}_dark")},
)

CSS = """
footer { display: none !important; }
.gradio-container { max-width: 1280px !important; margin: 0 auto !important; }
.prose code { background: #444448 !important; color: #F4F4F6 !important; }

/* header */
.hd { border: 1px solid #58585E; border-radius: 14px; padding: 18px 24px; background: #353538;
      display: flex; justify-content: space-between; align-items: center; gap: 18px; flex-wrap: wrap; }
.hd-k { font: 600 .72rem 'JetBrains Mono', ui-monospace, monospace; letter-spacing: .14em; color: #B4B4BA; }
.hd h1 { margin: 2px 0 4px !important; color: #FFFFFF !important; font-size: 1.9rem !important; }
.hd p { margin: 0 !important; color: #DCDCE0; font-size: .98rem; }
.hd-links { display: flex; gap: 8px; flex-wrap: wrap; }
.hd-links a { font: 600 .78rem 'JetBrains Mono', ui-monospace, monospace; color: #F4F4F6 !important;
              text-decoration: none !important; border: 1px solid #58585E; border-radius: 99px;
              padding: 6px 12px; background: #2A2A2D; transition: background .15s, border-color .15s; }
.hd-links a:hover { background: #444448; border-color: #8A8A90; }

/* report */
.rp { --mono: 'JetBrains Mono', ui-monospace, Menlo, Consolas, monospace;
      background: #353538; border: 1px solid #58585E; border-radius: 14px; padding: 20px 24px; }
.rp-top { display: flex; justify-content: space-between; gap: 12px; flex-wrap: wrap; font: 600 .72rem var(--mono);
          letter-spacing: .12em; color: #B4B4BA; padding-bottom: 12px; border-bottom: 1px dashed #58585E; }

.rp-verdict { --v: #C4C4CA; display: flex; align-items: center; gap: 22px; padding: 20px 0 4px; flex-wrap: wrap; }
.rp-fake { --v: #FF4D5E; } .rp-unsure { --v: #FFC23D; } .rp-real { --v: #2BD38A; }
.rp-stamp { font: 800 2.1rem var(--mono); letter-spacing: .14em; color: var(--v);
            border: 3px solid var(--v); border-radius: 8px; padding: 4px 16px; transform: rotate(-3deg);
            display: flex; align-items: baseline; gap: 14px; white-space: nowrap; }
.rp-stamp span { font-size: 1.5rem; letter-spacing: 0; color: #FFFFFF; }
.rp-meter-wrap { flex: 1; min-width: 180px; }
.rp-meter { position: relative; height: 8px; border-radius: 99px;
            background: linear-gradient(90deg, #2BD38A, #FFC23D 50%, #FF4D5E); }
.rp-meter em { position: absolute; top: 10px; width: 1px; height: 6px; background: #8A8A90; }
.rp-meter div { position: absolute; top: -5px; width: 4px; height: 18px; margin-left: -2px;
                background: #FFFFFF; border-radius: 2px; box-shadow: 0 0 0 2px #353538; }
.rp-axis { display: flex; justify-content: space-between; gap: 8px; font: .7rem var(--mono); color: #B4B4BA; margin-top: 8px; }
.rp-note { margin: 10px 0 0 !important; color: #DCDCE0; font-size: .95rem; }

.rp-sec { margin-top: 20px; }
.rp-sec-h { display: flex; justify-content: space-between; gap: 12px; font: 600 .72rem var(--mono);
            letter-spacing: .12em; color: #B4B4BA; margin-bottom: 8px; }
.rp-sec-h b { color: #F4F4F6; margin-right: 8px; font-weight: 600; }
.rp-sec-a { letter-spacing: .04em; font-weight: 400; color: #8A8A90; }

.rp-quote { margin: 0; padding: 4px 0 4px 16px; border-left: 3px solid var(--v, #C4C4CA);
            font: italic 1.4rem/1.5 Georgia, 'Times New Roman', serif; color: #FFFFFF; }
.rp-desc { margin: 0; font-size: 1.12rem; line-height: 1.8; color: #F4F4F6; }
.rp-hl { font-weight: 700; border-bottom: 3px solid var(--c); }
.rp-pill { display: inline-block; font: 700 .78rem var(--mono); color: #1E1E21; background: #E8E8EC;
           border-radius: 99px; padding: 0 8px; line-height: 1.6; }

.rp-ev { display: grid; grid-template-columns: 26px minmax(110px, 160px) 1fr 58px; align-items: center; gap: 10px;
         padding: 5px 0; font: .85rem var(--mono); color: #F4F4F6; }
.rp-ev-n { color: #B4B4BA; }
.rp-ev-l { white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }
.rp-ev-l i, .rp-rh i { display: inline-block; width: 8px; height: 8px; border-radius: 50%; margin-right: 7px; }
.rp-ev-t { height: 8px; background: #444448; border-radius: 99px; overflow: hidden; }
.rp-ev-t b { display: block; height: 100%; border-radius: 99px; }
.rp-ev-v { text-align: right; font-weight: 700; }

.rp-mx-wrap { overflow-x: auto; }
.rp-mx { width: 100%; min-width: 360px; table-layout: fixed; border-collapse: separate; border-spacing: 4px; border: none !important; }
.rp-mx tr, .rp-mx th, .rp-mx td { border: none !important; background-color: transparent; }
.rp-mx th { font: 600 .72rem var(--mono); color: #B4B4BA; text-align: center; padding: 2px; }
.rp-mx th.rp-rh { text-align: left; color: #F4F4F6; white-space: nowrap; }
.rp-cell { position: relative; text-align: center; font: 700 .85rem var(--mono); border-radius: 6px; padding: 9px 0; }
.rp-cell.rp-top3 { outline: 2px solid #FFFFFF; outline-offset: 2px; box-shadow: 0 0 0 2px #1E1E21 inset; }
.rp-cell sup { position: absolute; top: -7px; left: -7px; width: 16px; height: 16px; border-radius: 50%;
               background: #FFFFFF; color: #1E1E21; font-size: .62rem; line-height: 16px; text-align: center;
               box-shadow: 0 0 0 2px #353538; }
.rp-legend { display: flex; align-items: center; gap: 8px; margin-top: 8px; font: .7rem var(--mono); color: #B4B4BA; flex-wrap: wrap; }
.rp-legend-bar { width: 120px; height: 8px; border-radius: 99px;
                 background: linear-gradient(90deg, rgba(232,232,236,.06), rgba(232,232,236,1)); }
.rp-legend-k { margin-left: auto; }
.rp-legend-k i { display: inline-block; width: 10px; height: 10px; border: 2px solid #FFFFFF; border-radius: 3px;
                 vertical-align: -1px; margin-right: 6px; }

.rp-tl { display: block; width: 100%; height: 120px; background: #2A2A2D; border-radius: 8px; }
.rp-tl rect { transition: opacity .15s; } .rp-tl rect:hover { opacity: .7; }
.rp-tl-g { stroke: #58585E; stroke-width: 1; stroke-dasharray: 4 4; vector-effect: non-scaling-stroke; }
.rp-tl-agg { stroke: #FFFFFF; stroke-width: 1.5; vector-effect: non-scaling-stroke; }
.rp-tl-s { display: flex; gap: 18px; flex-wrap: wrap; margin-top: 8px; font: .78rem var(--mono); color: #DCDCE0; }
.rp-tl-s b { color: #FFFFFF; }
.rp-tl-k { display: inline-block; width: 14px; height: 2px; background: #FFFFFF; vertical-align: 3px; margin-right: 6px; }

.rp-foot { margin-top: 16px; padding-top: 10px; border-top: 1px dashed #58585E;
           font: .72rem var(--mono); color: #B4B4BA; }
.rp-msg { padding: 28px 0 12px; }
.rp-msg-t { font: 700 1.5rem var(--mono); color: #FFFFFF; }
.rp-msg-b { color: #B4B4BA; margin-top: 6px; }
.rp-chips { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 16px; }
.rp-chips span { font: .72rem var(--mono); color: #DCDCE0; border: 1px dashed #58585E; border-radius: 99px; padding: 4px 10px; }
.rp-scan { position: relative; height: 4px; margin-top: 18px; background: #444448; border-radius: 99px; overflow: hidden; }
.rp-scan div { position: absolute; inset: 0 auto 0 0; width: 30%; background: #E8E8EC; border-radius: 99px;
               animation: rp-scan 1.4s ease-in-out infinite; }
@keyframes rp-scan { 0% { left: -30%; } 100% { left: 100%; } }
@media (prefers-reduced-motion: reduce) { .rp-scan div { animation: none; width: 100%; opacity: .4; } }

/* phones */
@media (max-width: 640px) {
  .hd { padding: 16px 18px; }
  .hd h1 { font-size: 1.6rem !important; }
  .rp { padding: 16px; }
  .rp-stamp { font-size: 1.6rem; gap: 10px; } .rp-stamp span { font-size: 1.15rem; }
  .rp-quote { font-size: 1.15rem; }
  .rp-desc { font-size: 1rem; }
  .rp-ev { grid-template-columns: 22px minmax(96px, 1fr) 1fr 52px; gap: 8px; font-size: .78rem; }
  .rp-legend-k { margin-left: 0; }
  .rp-sec-a { display: none; }
}
"""

HEADER = """
<div class="hd">
  <div>
    <div class="hd-k">FACE FORGERY ANALYSIS · 4 REGIONS × 5 ARTIFACT TYPES</div>
    <h1>DeepClip</h1>
    <p>Not just <i>whether</i> a face is fake, but <i>where</i> and <i>how</i>.</p>
  </div>
  <div class="hd-links">
    <a href="https://github.com/SEOYUNJE/DeepClip" target="_blank" rel="noopener">GitHub ↗</a>
    <a href="https://huggingface.co/KoreaPeter/deepclip_b5" target="_blank" rel="noopener">deepclip_b5 ↗</a>
    <a href="https://pypi.org/project/deepclip/" target="_blank" rel="noopener">pip install deepclip ↗</a>
  </div>
</div>
"""

GUIDE = """
**4 Regions**
- `face`: the whole face, incl. its boundary with the background
- `eyes`: both eyes and the eyelids
- `nose`: the nose bridge and nostrils
- `mouth`: lips, teeth and the area around the mouth

**5 Artifact types**
- `blur`: unnatural blur, softer than the rest of the face
- `color`: unnatural color variations, tone mismatch with the skin
- `texture`: unusual texture patterns, too smooth or repeated skin
- `structure`: structural distortion, warped or misplaced shapes
- `blend`: blending artifacts, visible seams where the fake meets the real
"""

# ── UI ───────────────────────────────────────────────────────────────────────
with gr.Blocks(title="DeepClip · Face Forgery Analysis", delete_cache=(60, 300)) as demo:
    gr.HTML(HEADER)

    with gr.Row(equal_height=False):
        with gr.Column(scale=5, min_width=300):
            file_input = gr.File(
                label="Upload Image or Video",
                type="filepath",
                file_types=["image", "video"],
                height=140,
            )
            image_preview = gr.Image(
                label="Evidence", visible=False, interactive=False, height=320
            )
            video_preview = gr.Video(
                label="Evidence", visible=False, interactive=False, height=320
            )

            with gr.Group(visible=False) as video_opts:
                with gr.Row():
                    frames_in = gr.Slider(
                        8,
                        40,
                        value=NUM_FRAMES,
                        step=4,
                        label="Frames to sample",
                        info="More frames: steadier score, slower on CPU",
                    )
                    agg_in = gr.Radio(
                        AGG_MODES,
                        value="conf",
                        label="Aggregation",
                        info="conf: confidence-weighted · mean · vote",
                    )
                rerun_btn = gr.Button(
                    "Re-analyze with these options", variant="primary", size="md"
                )

            # gr.Examples on a gr.File only lists file names, so the examples go to a hidden
            # gr.Image (shown as thumbnails) and are copied into the file input from there
            example_holder = gr.Image(type="filepath", visible=False)
            gr.Examples(
                examples=EXAMPLES, inputs=example_holder, label="Example Images"
            )
            with gr.Accordion("Regions & Artifact Types", open=False):
                gr.Markdown(GUIDE)

        with gr.Column(scale=7, min_width=360):
            report_output = gr.HTML(IDLE)
            with gr.Accordion("Raw scores (JSON)", open=False):
                raw_output = gr.JSON(label="Result", show_label=False)

    run_opts = {
        "fn": predict,
        "inputs": [file_input, frames_in, agg_in],
        "outputs": [report_output, raw_output],
        "concurrency_id": "deepclip",
        "concurrency_limit": 1,  # CPU Space: one analysis at a time, the rest wait in the queue
        "trigger_mode": "always_last",
        "show_progress": "hidden",  # the report card shows its own 'Analyzing…' state
    }

    example_holder.change(
        lambda p: p, inputs=example_holder, outputs=file_input, api_visibility="private"
    )
    # upload -> preview, then run the model right away (no Analyze button)
    file_input.change(
        show_preview,
        inputs=file_input,
        outputs=[image_preview, video_preview, video_opts],
        api_visibility="private",
    # "undocumented": still callable at /gradio_api/call/analyze, but not exposed as an MCP tool
    ).then(api_name="analyze", api_visibility="undocumented", **run_opts)
    rerun_btn.click(api_visibility="private", **run_opts)

    register_mcp_tools(demo)

if __name__ == "__main__":
    start_preload()
    demo.queue(default_concurrency_limit=1, max_size=4).launch(theme=THEME, css=CSS, mcp_server=True)
