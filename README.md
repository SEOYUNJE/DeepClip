# DeepClip

<!-- mcp-name: io.github.SEOYUNJE/deepclip -->

<p align="center">
  <img src="https://img.shields.io/github/license/SEOYUNJE/DeepClip?style=flat-square&color=555555&logo=github&logoColor=white" alt="License">
  <img src="https://img.shields.io/github/stars/SEOYUNJE/DeepClip?style=flat-square&color=FFD700&logo=github&logoColor=white" alt="Stars">
  <img src="https://img.shields.io/github/v/release/SEOYUNJE/DeepClip?style=flat-square&color=orange&logo=github&logoColor=white" alt="Release">
  <img src="https://img.shields.io/pypi/v/deepclip?style=flat-square&color=3775A9&logo=pypi&logoColor=white" alt="PyPI">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/PyTorch-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch">
  <a href="https://huggingface.co/spaces/KoreaPeter/deepclip"><img src="https://img.shields.io/badge/🤗%20Spaces-Demo-FFD21E?style=flat-square" alt="Hugging Face Spaces"></a>
  <a href="https://huggingface.co/datasets/KoreaPeter/faceforensics-c23-forgery-annotation"><img src="https://img.shields.io/badge/🤗%20Dataset-FF++%20Annotation-FFD21E?style=flat-square" alt="Hugging Face Dataset"></a>
</p>

<p align="center">
  <b>Region-Aware Face Forgery Artifact Description with Contrastive Language-Image Pre-training</b><br>
  <sub>4 face regions × 5 artifact types: not just <i>whether</i> a face is fake, but <i>where</i> and <i>how</i>.</sub>
</p>

<p align="center">
  <img src="assets/deepclip_architecture.png" alt="DeepClip architecture" width="100%">
</p>


## 📌 Contents

- [💡 What DeepClip Predicts](#-what-deepclip-predicts) - Fake probability plus 20 artifact scores (4 face regions × 5 artifact types)
- [🏗️ Architecture](#-architecture) - DeepGuard's MS-Eff-GCViT image encoder aligned with frozen CLIP text embeddings
- [🧬 Model Zoo](#-model-zoo) - `deepclip_b0`, `deepclip_b5`, their LoRA text encoder versions `deepclip_b0_v2`, `deepclip_b5_v2` and the attention pooling versions `deepclip_b0_v2_ap`, `deepclip_b5_v2_ap`
- [🤗 Try It Live: Hugging Face Spaces](#-try-it-live-hugging-face-spaces) - Upload an image or video to the Hugging Face Space, no install needed
- [🔮 Predict Image & Video](#-predict-image--video) - Detect deepfakes and their artifacts via the Hugging Face Hub or `deepclip.detect`
- [🤖 Use as an MCP Tool](#-use-as-an-mcp-tool) - Let AI agents (Claude, Cursor, ...) check images and videos for deepfakes through the `deepclip-mcp` server, or the hosted remote server
- [🧭 Skills Workflow](#-skills-workflow) - How the plugin's two skills take you from a quick check to a written report
- [🐳 Building Docker Image](#-building-docker-image) - Build or pull the FF++ preprocessing image
- [🏃 Running Docker](#-running-docker) - Run the preprocessing pipeline on `DATA_ROOT`
- [🗂️ Data Preparation](#️-data-preparation) - The 5 preprocessing steps from FF++ videos to annotated face crops
- [🚀 Training](#-training) - Train DeepClip with `train_deepclip.py` and W&B experiment tracking
- [📈 Model Evaluation](#-model-evaluation) - Benchmark a pretrained model on deepfake videos with `test_deepclip.py`
- [⚖️ License](#-license) - MIT license

## 💡 What DeepClip Predicts

DeepClip scores a face image against CLIP text captions. Besides the **fake probability**, it gives an
**artifact score** for each pair of a face region and a forgery artifact type, so you can see *where* and *what kind of*
forgery the model sees.

| | Values |
| --- | --- |
| **Region** | `face`, `eyes`, `nose`, `mouth` |
| **Artifact type** | `blur`, `color`, `texture`, `structure`, `blend` |

- **Fake probability**: `1 - p_real`, where `p_real` is the score of the caption *"a photo of a real face."*
- **Artifact scores**: 4 regions × 5 types = 20 captions such as *"... blending artifacts on the mouth"*, each a probability in `[0, 1]`.

<p align="center">
  <img src="assets/artifact_map.png" alt="DeepClip artifact map (region × type)" width="50%">
</p>

## 🏗️ Architecture

DeepClip combines the **MS-Eff-GCViT** image encoder of [DeepGuard](https://github.com/HanMoonSub/DeepGuard) with the
text encoder of **CLIP**.

- **(1) Training**: every fake face gets a caption built from one (region, artifact type) pair sampled from its
  `pair_label`. The image encoder (trainable) is aligned with the frozen CLIP text embeddings with a multi-positive
  sigmoid loss (SigLIP). The 21 caption embeddings are computed once and kept in a table, so the text encoder is not
  run during training.
  - **Text fine-tuning (`*_v2`)**: the CLIP text encoder is part of the model and is trained with **LoRA**
    (`lora_r`, `lora_alpha`, `lora_drop`) on the q, k, v and out projections of every text attention block, while the
    CLIP weights stay frozen. The 21 captions are embedded by the text encoder at every step, so the caption embeddings
    adapt together with the image encoder.
  - **Attention pooling (`*_v2_ap`)**: `*_v2` with two changes in the image encoder (**GCViTV2**): the global average
    pooling of the last feature map is replaced by the **attention pooling of CLIP** (`AttentionPool2d`: a query from
    the mean token attends to every spatial token), and RMSNorm by **LayerNorm** (`image_norm: layernorm`,
    `image_pool: attn`). The LoRA rank is raised to r=8 (alpha 16).
- **(2) Inference**: the similarity to *"a photo of a real face."* gives the fake probability, and the similarity to
  the 20 region–artifact captions gives the artifact map.

## 🧬 Model Zoo

| Model | Resolution | Image Encoder | Text Encoder | Params | FLOPs | Model Config |
| ----- | ---------- | ------------- | ------------ | ------ | ----- | ------------ |
| ⚡ deepclip_b0 | 224 X 224 | ms_eff_gcvit_b0 | CLIP ViT-B/16 (frozen) | 8.82M | 0.83G | [spec](deepclip/config/deepclip_b0.yaml) |
| 🔥 deepclip_b5 | 384 X 384 | ms_eff_gcvit_b5 | CLIP ViT-L/14 (frozen) | 50.61M | 13.26G | [spec](deepclip/config/deepclip_b5.yaml) |
| ⚡ deepclip_b0_v2 | 224 X 224 | ms_eff_gcvit_b0 | CLIP ViT-B/16 (LoRA) | 72.44M | 15.18G | [spec](deepclip/config/deepclip_b0_v2.yaml) |
| 🔥 deepclip_b5_v2 | 384 X 384 | ms_eff_gcvit_b5 | CLIP ViT-L/14 (LoRA) | 174.56M | 45.49G | [spec](deepclip/config/deepclip_b5_v2.yaml) |
| ⚡ deepclip_b0_v2_ap | 224 X 224 | ms_eff_gcvit_b0 (attn pool) | CLIP ViT-B/16 (LoRA) | 73.07M | 15.27G | [spec](deepclip/config/deepclip_b0_v2_ap.yaml) |
| 🔥 deepclip_b5_v2_ap | 384 X 384 | ms_eff_gcvit_b5 (attn pool) | CLIP ViT-L/14 (LoRA) | 176.64M | 45.72G | [spec](deepclip/config/deepclip_b5_v2_ap.yaml) |

`deepclip_b0` and `deepclip_b5` don't keep the text encoder: the frozen CLIP text encoder embeds the 21 captions once
and only the embeddings (`text_table`) are kept, so Params and FLOPs (multiply-accumulates, one image) are of the
image encoder. `*_v2` keep the whole text encoder with LoRA (r=4: 0.20M for ViT-B/16, 0.29M for ViT-L/14), so Params
are image + text encoder and FLOPs are one image plus the 21 captions. At inference the caption embeddings are cached,
so each further image costs only the image encoder (0.83G for b0, 13.26G for b5). `*_v2_ap` use LoRA r=8 (0.39M for
ViT-B/16, 0.59M for ViT-L/14), and the attention pooling adds 0.44M (b0) / 1.78M (b5) parameters to the image encoder,
so a further image costs 0.84G (b0) / 13.38G (b5).

## 🤗 Try It Live: Hugging Face Spaces

Try DeepClip in the browser on [**Hugging Face Spaces**](https://huggingface.co/spaces/KoreaPeter/deepclip), with no
install needed.

<table align="center">
  <tr>
    <td align="center">
      <div>📝</div>
      <b>Face Forgery Artifact Description</b>
      <br/>
      <sub>Upload an image or video → fake probability + region × artifact captions in text</sub>
      <br/><br/>
      <table cellpadding="4" cellspacing="0" bgcolor="#000000"><tr><td>
        <a href="https://huggingface.co/spaces/KoreaPeter/deepclip">
          <img src="https://huggingface.co/datasets/huggingface/badges/resolve/main/open-in-hf-spaces-md.svg" alt="Open Face Forgery Artifact Description in Spaces">
        </a>
      </td></tr></table>
    </td>
  </tr>
</table>

<p align="center">
  <sub>💛 Enjoying the demos? Please leave a ❤️ like on the Space — it means a lot to us!</sub>
</p>

## 🔮 Predict Image & Video

Both options detect the largest face with YOLO (`yolov8n-face`, downloaded to `~/.cache/deepclip` on the first run),
crop it with a margin and run DeepClip on the crop.

### Option A: HuggingFace

The pretrained models are on the Hugging Face Hub as
[`KoreaPeter/deepclip_b0`](https://huggingface.co/KoreaPeter/deepclip_b0) and
[`KoreaPeter/deepclip_b5`](https://huggingface.co/KoreaPeter/deepclip_b5). The Hub code imports `deepclip`, so install
it together with `transformers`:

```bash
pip install "deepclip[detect]" transformers
```

> [!NOTE]
> The models are gated because they were trained on FaceForensics++. Accept the terms on the model page and log in
> with `hf auth login` before the first download.

```python
from transformers import pipeline

# 🖼 Image classification
clf = pipeline(
    "image-classification",
    model="KoreaPeter/deepclip_b0",  # or KoreaPeter/deepclip_b5
    trust_remote_code=True,
)
result = clf("face.jpg")
# [{'label': 'fake', 'score': 0.9712}, {'label': 'real', 'score': 0.0288}]

result = clf("face.jpg", return_artifacts=True)
# [..., {'artifacts': {'face': {'blur': 0.12, ...}, 'eyes': {...}, 'nose': {...}, 'mouth': {...}}}]

# 🎬 Video classification
clf = pipeline(
    "video-classification",
    model="KoreaPeter/deepclip_b0",
    trust_remote_code=True,
)
result = clf("video.mp4", num_frames=20, agg_mode="conf", return_artifacts=True)
# [{'label': 'fake', 'score': 0.9634}, {'label': 'real', 'score': 0.0366}, {'artifacts': {...}}]
```

| Argument | Pipeline | Description |
| -------- | -------- | ----------- |
| `margin_ratio`, `conf_thres`, `min_face_ratio`, `tta_hflip` | both | Same as Option B |
| `return_artifacts` | both | Append the 20 artifact scores (mean over the frames for videos) |
| `num_frames`, `agg_mode` | video | Same as Option B |
| `return_frame_scores` | video | Append the fake probability of every sampled frame |

When no face is found, both pipelines return `[{'label': 'no_face_detected', 'score': -1.0}]`.

### Option B: Pip

```bash
pip install "deepclip[detect]"
```

The `detect` extra installs [`ultralytics`](https://github.com/ultralytics/ultralytics) for the YOLO face detection
used by `deepclip.detect`. If you only need the models (`timm.create_model("deepclip_b0", pretrained=True)`),
`pip install deepclip` is enough.

> [!NOTE]
> Importing `deepclip.detect` without the extra raises an error that tells you to run `pip install "deepclip[detect]"`.

#### Predict DeepFake Image

```python
from deepclip.detect import ClipImagePredictor

# Initialize the predictor
predictor = ClipImagePredictor(
            margin_ratio = 0.2, # Margin ratio around the detected face crop
            conf_thres = 0.5, # Confidence threshold for face detection
            min_face_ratio = 0.01, # Minimum face-to-frame size ratio to process
            model_name = "deepclip_b0", # deepclip_b0, deepclip_b5
            )

# Fake probability only
prob = predictor.predict_img(
            img_path = "path/to/image.jpg",
            tta_hflip = 0.0 # Horizontal Flip for Test-Time Augmentation
            )
print(f"Deepfake Probability: {prob:.4f}")

# Fake probability + artifact scores
result = predictor.predict_img_artifacts(img_path = "path/to/image.jpg")
print(result["prob"])                       # fake probability
print(result["artifacts"]["mouth"]["blend"]) # blending artifacts on the mouth
```

#### Predict DeepFake Video

```python
from deepclip.detect import ClipVideoPredictor

# Initialize the predictor
predictor = ClipVideoPredictor(
            margin_ratio = 0.2, # Margin ratio around the detected face crop
            conf_thres = 0.5, # Confidence threshold for face detection
            min_face_ratio = 0.01, # Minimum face-to-frame size ratio to process
            model_name = "deepclip_b0", # deepclip_b0, deepclip_b5
            )

# Fake probability only
prob = predictor.predict_video(
            video_path = "path/to/video.mp4",
            num_frames = 20, # Number of frames to sample per video
            agg_mode = "conf", # Aggregation Method: 'conf', 'mean', 'vote'
            tta_hflip = 0.0 # Horizontal Flip for Test-Time Augmentation
            )
print(f"Deepfake Probability: {prob:.4f}")

# Fake probability + artifact scores (mean over the frames)
result = predictor.predict_video_artifacts(video_path = "path/to/video.mp4", num_frames = 20)
```

**Output of `predict_*_artifacts`**

```python
{
    "prob": 0.9634,               # fake probability (aggregated with agg_mode for videos)
    "artifacts": {                # None when no face is found (prob is 0.5)
        "face":  {"blur": 0.12, "color": 0.08, "texture": 0.21, "structure": 0.05, "blend": 0.64},
        "eyes":  {...},
        "nose":  {...},
        "mouth": {...},
    },
}
```

| `agg_mode` | Frame Aggregation |
| ---------- | ----------------- |
| `conf` | Mean of the confident frames (> 0.8 or < 0.2) when enough frames agree, otherwise mean |
| `mean` | Mean of all frames |
| `vote` | Ratio of frames with probability > 0.5 |

## 🤖 Use as an MCP Tool

`deepclip-mcp` is a local [MCP](https://modelcontextprotocol.io) server that lets AI agents such as Claude Code,
Claude Desktop and Cursor check images and videos for deepfakes. It runs on your machine: the agent passes local file
paths, and nothing is uploaded.

**Before you add it:** install [`uv`](https://docs.astral.sh/uv/), then run `uv tool install "deepclip[mcp]"` once.
The first start downloads PyTorch (a few GB), which can take longer than the 30 seconds MCP clients wait.

**Claude Code plugin** (recommended): the MCP server plus two skills: `face-forgery-scan` answers a quick "is this
fake?" in chat, and `face-forgery-report` writes a report file with per-region artifact maps

```bash
/plugin marketplace add SEOYUNJE/DeepClip
/plugin install deepclip@deepclip
```

**Claude Code** (MCP server only)

```bash
claude mcp add deepclip -- uvx --from "deepclip[mcp]" deepclip-mcp
```

**Claude Desktop, Cursor and other clients** (`claude_desktop_config.json`, `.cursor/mcp.json`, ...)

```json
{
  "mcpServers": {
    "deepclip": {
      "command": "uvx",
      "args": ["--from", "deepclip[mcp]", "deepclip-mcp"]
    }
  }
}
```

Without `uv`: `pip install "deepclip[mcp]"`, then use `deepclip-mcp` as the command.

| Tool | Arguments | Returns |
| ---- | --------- | ------- |
| `detect_image_forgery` | `image_path`, `mode` | Fake probability + artifact scores of the largest face in an image |
| `detect_video_forgery` | `video_path`, `mode`, `num_frames` (20), `agg_mode` (`conf`) | The same, aggregated over sampled frames (see [`agg_mode`](#option-b-pip)) |

`mode` is `fast` (default, `deepclip_b0_v2_ap`, fine on CPU) or `pro` (`deepclip_b5_v2_ap`, slower but more accurate).
Both tools return `face_found`, `prob`, `artifacts` (the same shape as [`predict_*_artifacts`](#option-b-pip)) and
`model`. `face_found: false` means no face was found or the file could not be read, so treat it as no result, not as
a 50% verdict. The first call of each mode downloads and loads the model, so it takes a while.

The local server works on local files only, not URLs. The score is a statistical estimate from a model trained on
FaceForensics++, not proof.

### 🌐 Remote server

Nothing to install: the [Hugging Face Space](https://huggingface.co/spaces/KoreaPeter/deepclip) also serves the same
two tools over MCP, so a client can call DeepClip without PyTorch on your machine. The endpoint (streamable HTTP) is

```
https://koreapeter-deepclip.hf.space/gradio_api/mcp/
```

**Claude Code**

```bash
claude mcp add --transport http deepclip https://koreapeter-deepclip.hf.space/gradio_api/mcp/
```

**Claude Desktop, Cursor and other clients** (`claude_desktop_config.json`, `.cursor/mcp.json`, ...)

```json
{
  "mcpServers": {
    "deepclip": {
      "url": "https://koreapeter-deepclip.hf.space/gradio_api/mcp/"
    }
  }
}
```

The tools are `detect_image_forgery(file, mode)` and `detect_video_forgery(file, mode, num_frames, agg_mode)`, and they
return the same `face_found`, `prob`, `artifacts` and `model` as the local server. The difference is the input: `file`
is a **public `http://` or `https://` URL** of an image or video. Local file paths and `localhost` URLs are rejected, so
if you only have a local file, put it somewhere publicly reachable first, or use the local server above.

- **Limits:** images up to 10 MB; videos up to 50 MB and 120 seconds; `num_frames` 1 to 40. Requests run one at a time
  (4 can wait in the queue).
- **Speed:** `fast` is `deepclip_b0_v2_ap`, `pro` is `deepclip_b5_v2_ap` and is slower. The first
  call after the Space has been asleep can take minutes while it wakes up.
- **Privacy:** the Space downloads your URL and keeps the file for a few minutes at most. Use the local server for anything sensitive.
- **Availability:** this is the free hosted demo Space, so availability is best-effort.
- **Use:** research and education only, under the FaceForensics++ terms. The score is a statistical estimate, not
  proof.

## 🧭 Skills Workflow

The [Claude Code plugin](#-use-as-an-mcp-tool) ships two skills on top of the MCP tools. They are picked from what you
ask, so there is no command to remember.

1. **face-forgery-scan** - Activates when you ask whether the face in one image or video is fake. Runs `fast`, adds
   `pro` when the result is inconclusive, and answers in chat with the verdict, the fake probability and the artifacts
   that stand out.

2. **face-forgery-report** - Activates when you want the check written up, or want several files checked at once.
   Saves `deepfake-report-<date>.md` with a summary table, a region × type artifact map (SVG) for each manipulated or
   inconclusive file and a `fast` / `pro` comparison. When the two models disagree, it includes both maps. An existing
   report is never overwritten.

A typical session starts with a scan (*"Is this a deepfake?"*) and ends with a report when the answer has to be kept
or shared (*"Write that up with the evidence."*).

Both skills report a statistical estimate, not proof, and never call a file definitely real or definitely fake.

## 🐳 Building Docker Image

Build from the repository root (GPU, or CPU with `--build-arg BASE_IMAGE=python:3.11-slim`):

```bash
docker build -f preprocess/Dockerfile -t deepclip-preprocess:gpu .
```

Or pull the prebuilt image from [Docker Hub](https://hub.docker.com/r/seoyunje/deepclip-preprocess) (`gpu` / `cpu`):

```bash
docker pull seoyunje/deepclip-preprocess:gpu
```

## 🏃 Running Docker

```bash
docker run --gpus all --shm-size=8g --rm -v <DATA_ROOT>:/data -v deepclip-cache:/root/.cache/deepclip -it seoyunje/deepclip-preprocess:gpu
```

`<DATA_ROOT>` holds the FF++ videos and `csv/FF++_Metadata.csv`. The weights are downloaded to the `deepclip-cache` volume on the first run.
Set `STEPS` (e.g. `-e STEPS=3,4,5`) to run only some steps, and `*_ARGS` to override a step's arguments (see [preprocess/README.md](preprocess/README.md#steps-and-arguments)).

## 🗂️ Data Preparation

**Preprocessed dataset:** the videos and the preprocessing outputs (crops, boxes, forgery masks,
`raw_annotation.parquet`, `train_clip_frame_metadata.csv`) are on the Hugging Face Hub as
[`KoreaPeter/faceforensics-c23-forgery-annotation`](https://huggingface.co/datasets/KoreaPeter/faceforensics-c23-forgery-annotation)
(gated: agree to the FaceForensics Terms of Use). Download it to skip the preprocessing
(see [preprocess/README.md](preprocess/README.md#download-from-the-hugging-face-hub)), or customize the steps with
Docker to build your own version.

To preprocess from scratch, download the FaceForensics++ (c23) videos and csv files from [Kaggle](https://www.kaggle.com/datasets/xdxd003/ff-c23) into `DATA_ROOT`. The pipeline runs 5 steps, writing every output to `DATA_ROOT`:

1. `split_data` - train / test metadata
2. `detect_original_face` - YOLO face boxes of the real videos, reused for their fakes (pixel-aligned pairs)
3. `crop_face` - face crops of the real and fake videos
4. `generate_landmark` - dlib 68 landmarks of the fake crops
5. `raw_annotation` - SSIM forgery masks, forged regions and artifact flags (`raw_annotation.parquet`, `pair_label`)

Without Docker, run each step with `python -m preprocess.<step> --root-dir DATA_ROOT` after `pip install -r preprocess/requirements.txt`. Details in [preprocess/README.md](preprocess/README.md).

## 🚀 Training

`train_deepclip.py` and `test_deepclip.py` run against the full repo, not the pip package.
Clone it and install the full dev environment:

```bash
git clone https://github.com/SEOYUNJE/DeepClip.git
cd DeepClip
pip install -r requirements.txt
```

DeepClip is trained on the frame-level FaceForensics++ dataset with its forgery annotation.
We recommend **Weights & Biases (W&B)** for experiment tracking (`--wandb-api-key` is required).

```python
!python train_deepclip.py \
    --root-dir DATA_ROOT \
    --model-name "deepclip_b0" \ # deepclip_b0, deepclip_b5, deepclip_b0_v2, deepclip_b5_v2, deepclip_b0_v2_ap, deepclip_b5_v2_ap
    --output-dir "checkpoints" \ # Directory of the best checkpoint
    --seed 2025 \ # for reproducibility
    --wandb-api-key "your-api-key" # Write your own api key
```

`DATA_ROOT` must contain the frame metadata and the face crops:

```Plaintext
DATA_ROOT/
├── crops/
│   └── {vid}/
│       ├── 12.png
│       └── ...
└── train_clip_frame_metadata.csv   # vid, frame_idx, label (REAL/FAKE), ori_vid, pair_label
```

`pair_label` is a string of 20 `0`/`1` characters, one per (region, type) pair in the order
`face-blur, face-color, ..., mouth-blend` (index = 5 × region + type).

| Argument | Default | Description |
| -------- | ------- | ----------- |
| `--root-dir` | (required) | Root directory of the dataset |
| `--model-name` | `deepclip_b0` | `deepclip_b0`, `deepclip_b5`, `deepclip_b0_v2`, `deepclip_b5_v2`, `deepclip_b0_v2_ap` or `deepclip_b5_v2_ap` |
| `--config` | `deepclip/config/{model_name}.yaml` | Training recipe (model, LoRA, text sampling, loss, optimizer) |
| `--output-dir` | `.` | Directory of the best checkpoint |
| `--seed` | `2025` | Random seed |
| `--num-workers` | `cpu_count - 1` | DataLoader workers |
| `--debug` | off | Train on a small subset |
| `--wandb-api-key` | (required) | W&B API key |
| `--metadata` | `train_clip_frame_metadata.csv` | Metadata file under `--root-dir` |
| `--crop-dir` | `crops` | Face crop directory under `--root-dir` |

## 📈 Model Evaluation

`test_deepclip.py` evaluates a pretrained DeepClip model on deepfake videos and prints AUC, accuracy, log loss,
macro F1, the confusion matrix and per-class precision / recall / F1. Run it from the cloned repo
(see [🚀 Training](#-training)).

```python
!python test_deepclip.py \
    --root-dir DATA_ROOT \
    --dataset "celeb_df_v2" \ # celeb_df_v2, ff++, kodf
    --model-name "deepclip_b0" \ # deepclip_b0, deepclip_b5
    --margin-ratio 0.2 \
    --conf-thres 0.5 \
    --min-face-ratio 0.01 \
    --num-frames 20 \
    --agg-mode "conf" \ # conf, mean, vote
    --tta-hflip 0.0 \
    --top-k 3 # Number of top artifact scores used by the rule-based fake probability (1-20)
```

The final fake probability of a video is rule-based: `max(prob, S_art)`, where `S_art` is the sigmoid of the mean
of the top-k artifact logits. Artifacts can only raise the fake probability, never lower it.

Both models are trained on FaceForensics++ only.

### In-Domain Evaluation

Tested on the FaceForensics++ test set.

| Model | Test@AUC | Test@Accuracy | Test@Log Loss | Test@Macro F1 |
| ----- | -------- | ------------- | ------------- | ------------- |
| ⚡ deepclip_b0 | 0.9917 | 96.33% | 0.0959 | 0.9396 |
| 🔥 deepclip_b5 | 0.9935 | 98.08% | 0.0739 | 0.9672 |
| ⚡ deepclip_b0_v2 | 0.9923 | 96.33% | 0.1024 | 0.9394 |
| 🔥 deepclip_b5_v2 | **0.9960** | **98.25%** | **0.0667** | **0.9702** |

### Cross-Domain Evaluation

Tested on datasets not seen during training.

**Celeb-DF (v2)**

| Model | Test@AUC | Test@Accuracy | Test@Log Loss | Test@Macro F1 |
| ----- | -------- | ------------- | ------------- | ------------- |
| ⚡ deepclip_b0 | 0.6821 | 61.97% | 0.8823 | 0.6147 |
| 🔥 deepclip_b5 | 0.7674 | 74.13% | 0.7455 | **0.7162** |
| ⚡ deepclip_b0_v2 | 0.7799 | 70.46% | **0.6764** | 0.6930 |
| 🔥 deepclip_b5_v2 | **0.8010** | **77.80%** | 0.8903 | 0.7154 |

**KoDF**

| Model | Test@AUC | Test@Accuracy | Test@Log Loss | Test@Macro F1 |
| ----- | -------- | ------------- | ------------- | ------------- |
| ⚡ deepclip_b0 | 0.7726 | 68.83% | **1.5238** | 0.6791 |
| 🔥 deepclip_b5 | 0.8277 | 71.75% | 1.6868 | 0.7072 |
| ⚡ deepclip_b0_v2 | 0.7732 | 67.51% | 2.2001 | 0.6677 |
| 🔥 deepclip_b5_v2 | **0.8446** | **72.14%** | 2.1616 | **0.7107** |

## ⚖️ License

This project is licensed under the terms of the MIT license.
