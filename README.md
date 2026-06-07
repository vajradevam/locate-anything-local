# LocateAnything-3B x llama.cpp: a small grounding study

Run NVIDIA's **LocateAnything-3B** (vision-language *grounding* / open-vocabulary
object detection) locally with `llama.cpp`, on an Intel iGPU laptop, draw the
predicted bounding boxes onto images, and measure what the model can and cannot do.

- **Model:** [`yuuko-eth/LocateAnything-3B-GGUF`](https://huggingface.co/yuuko-eth/LocateAnything-3B-GGUF)
  (GGUF conversion of [`nvidia/LocateAnything-3B`](https://huggingface.co/nvidia/LocateAnything-3B))
- **Runtime:** `llama-mtmd-cli` from the **yuuko-eth fork** (built wherever you
  point `$LLAMA_CPP_DIR`), two builds: **CPU** and **Vulkan** (Iris Xe offload)
- **Benchmark hardware:** Intel i7-1165G7 (8 threads) + Iris Xe (TGL GT2), 16 GB RAM, no dGPU
- **Full writeup:** [`docs/report.pdf`](docs/report.pdf) (effectiveness + efficiency, with a roofline analysis)

---

## 1. What the model is and how it works

### Architecture
LocateAnything-3B is a **vision-language grounding** model: give it an image and
a phrase, it returns a **label + bounding box** (or a point). It is built from:

| Component | What it is |
|---|---|
| **Vision tower** | MoonViT-SO-400M (native-resolution ViT, handles up to ~2.5K images) |
| **Projector** | Eagle-style MLP, maps vision features into the LLM token space |
| **Language model** | Qwen2.5-3B-Instruct |

In the GGUF the language model reports `general.architecture = qwen2`, so it is a
**plain Qwen2.5-3B**. The "locate" ability comes from fine-tuning plus a set of
**added special tokens** in the vocabulary:

- structural: `<ref>` `</ref>` `<box>`
- coordinates: `<0>` `<1>` ... `<999>`, 1000 quantized tokens for a normalized
  coordinate axis.

So a detection is literally emitted as a token sequence:

```
<ref>cat</ref><box><134><88><421><377></box>
```

`(134, 88, 421, 377)` are coordinates in a **normalized [0, 1000]** space. To get
pixels: `x_px = x/1000 * image_width`, `y_px = y/1000 * image_height`.

### Parallel Box Decoding (PBD)
The original model's headline trick is **Parallel Box Decoding:** instead of
emitting the box one coordinate token at a time (autoregressive), it predicts a
whole fixed-length block in one parallel step, roughly 2.5x faster. **PBD is a
throughput optimization, not a correctness requirement.** The boxes are ordinary
vocab tokens, so an autoregressive runtime produces the *same* boxes, just a bit
slower.

### License
**NVIDIA License, non-commercial / research use only.** Bundles Qwen2.5-3B
(Qwen Research License) and MoonViT-SO-400M (MIT). Do not ship this commercially.

---

## 2. Compatibility note (important)

The model card recommends the author's fork
`github.com/yuuko-eth/llama.cpp @ mtmd-grounders` and warns that "stock llama.cpp
will not load these GGUFs." That warning is correct in practice, and the precise
reason matters:

- The **language model is plain `qwen2`**, which stock llama.cpp loads fine.
- The **vision tower's mmproj uses a custom `locateanything` projector** that
  stock llama.cpp does **not** implement; it errors with
  `unknown projector type: locateanything` and refuses to load the vision model.

So grounding **requires the fork**. Build it into any directory (a CPU `build/`
and a Vulkan `build-vulkan/`), and point the `LLAMA_CPP_DIR` env var (or
`config.LLAMA_CPP_DIR`) at it; a stock `llama.cpp` checkout is left untouched.
The fork's PBD speed-up is optional; we run autoregressively via
`llama-mtmd-cli`, which renders special tokens by default, so the `<box>` /
coordinate tokens come through and we parse them directly. See
[docs/verification.md](docs/verification.md) for the empirical load/run check.

---

## 3. Layout

```
locate-anything/
├── README.md
├── requirements.txt         # Python deps for the pipeline glue (pillow, pyarrow, huggingface_hub)
├── .gitignore               # ignores .venv/, model weights, LaTeX intermediates
├── locate/                  # importable library
│   ├── __init__.py
│   ├── config.py            # paths, build profiles (cpu/vulkan), quants, task templates, COCO-80
│   └── core.py              # run model -> parse boxes -> draw -> save (+ CLI)
├── experiments/             # runnable studies (each runs from the project root)
│   ├── extract_general.py   # sample 60 stratified COCO scenes -> data/general/
│   ├── batch.py             # run a set on cpu+vulkan, keep every artifact
│   ├── analyze.py           # aggregate a run -> stats.json  (--mode dogs|general)
│   ├── gallery.py           # contact sheet of results       (--mode dogs|general)
│   ├── probe_naming.py      # can a prompt make it NAME every object?
│   └── prompt_sweep.py      # does the text prompt matter? (hypothesis matrix)
├── scripts/
│   ├── download_model.sh    # hot-swappable quant downloader (+ shared mmproj)
│   └── bench.sh             # CPU vs Vulkan timing comparison
├── docs/                    # writeups
│   ├── report.tex / .pdf    # full technical report (effectiveness + efficiency)
│   ├── findings.md          # "does the text matter?" + single-image CPU/Vulkan
│   ├── verification.md      # stock-vs-fork load/run evidence
│   ├── dogs_report.md       # single-target study (60 hard dog images)
│   └── general_report.md    # class-agnostic study + the naming question
├── data/                    # manifests + ground truth (json); the images are gitignored
├── models/                  # GGUF weights land here (gitignored; fetched by download_model.sh)
└── outputs/                 # json / csv / logs are tracked; annotated images are gitignored
```

> **Images are not committed.** Both the study inputs (`data/`) and the
> generated annotations (`outputs/`) keep their JSON/CSV/log records in git but
> exclude all `*.jpg`. They are large and fully regenerable: re-fetch the inputs
> and redraw the annotations by running the studies in §6. The figures discussed
> in the writeups are embedded directly in [`docs/report.pdf`](docs/report.pdf),
> which stays self-contained. The full technical record lives in that report.

---

## 4. Setup

Three steps: build the llama.cpp fork, create a Python environment, fetch the
weights. Steps 2 and 3 are quick; step 1 is a one-time compile.

### 4.1 Build the llama.cpp fork (required)

The model's `locateanything` vision projector only loads on the
[`yuuko-eth` fork](https://github.com/yuuko-eth/llama.cpp) (see §2). Build it into
any directory and point `LLAMA_CPP_DIR` at it; a stock `llama.cpp` is left
untouched.

```bash
export LLAMA_CPP_DIR="$HOME/llama.cpp-grounders"   # any path you like
git clone -b mtmd-grounders https://github.com/yuuko-eth/llama.cpp "$LLAMA_CPP_DIR"
cd "$LLAMA_CPP_DIR"

cmake -B build         -DCMAKE_BUILD_TYPE=Release                    # CPU build
cmake --build build -j
cmake -B build-vulkan  -DCMAKE_BUILD_TYPE=Release -DGGML_VULKAN=ON   # Vulkan build (Iris Xe)
cmake --build build-vulkan -j
cd -
```

This produces `build/bin/llama-mtmd-cli` (CPU) and
`build-vulkan/bin/llama-mtmd-cli` (Vulkan). If `LLAMA_CPP_DIR` is unset the
pipeline falls back to the default in `locate/config.py`. The Vulkan build is
optional but recommended (see §8); drop it and pass `--build cpu` everywhere.

### 4.2 Python environment

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 4.3 Download the weights

```bash
# default quant (Q4_K_M, ~2.1 GB) + the shared BF16 mmproj -> models/
./scripts/download_model.sh

# ...or another quant later (hot-swappable):
./scripts/download_model.sh Q5_K_M
./scripts/download_model.sh --list
```

The GGUF weights are gitignored; this script (re)creates them under `models/`.

---

## 5. Usage

The library exposes a small CLI; run it as a module from the project root:

```bash
# single box
python -m locate --image data/cats_remote.jpg --phrase "the cats"

# multi-instance detection, on the Vulkan build (offload to Iris Xe)
python -m locate --image data/street.jpg --task multi --phrase "person" --build vulkan

# a point instead of a box
python -m locate --image data/bear.jpg --task point --phrase "the bear's nose"

# scene text
python -m locate --image data/stop_sign.jpg --task text
```

Each run prints the raw output, the parsed detections (normalized + pixel), the
llama.cpp timing, and writes an annotated image to `outputs/`. Switch quant with
`--quant Q5_K_M` (after downloading it); switch runtime with `--build cpu|vulkan`.

In Python:

```python
from locate import run, draw
res = run("data/bear.jpg", phrase="the bear", task="box", build="vulkan")
draw(res)
```

---

## 6. The studies

Two larger experiments live in `experiments/`, each with a writeup in `docs/`.

```bash
# Single-target: "Locate the dog." across 60 hard COCO scenes, both builds
python experiments/batch.py --data data/dogs --task box --phrase dog --resume
python experiments/analyze.py --mode dogs
python experiments/gallery.py --mode dogs
#   -> docs/dogs_report.md

# Class-agnostic: "find every object" + the naming question
python experiments/extract_general.py
python experiments/batch.py --data data/general --task detect --phrase object --resume
python experiments/analyze.py --mode general
python experiments/gallery.py --mode general
python experiments/probe_naming.py
#   -> docs/general_report.md
```

**Headline results** (this hardware, Q4_K_M, greedy):

- **Named target works.** A dog is grounded in **58/60** hard scenes (tiny,
  occluded, multiple, cluttered), with zero hallucinations; it abstains with
  `<box>None</box>` rather than invent a box.
- **Open-ended detection does not.** With a generic `object` prompt the model
  collapses to a median of **1 box/image** and recalls only **~11 to 12 %** of
  the objects present. It is a specific-target tool, not a general detector.
- **Naming is vocabulary-driven.** The query phrase becomes the label on every
  box, so a generic prompt labels everything `object`. Feeding the COCO-80
  category list unlocks real per-object names (and honest `None` abstention for
  absent classes), at 4 to 8x the latency.

---

## 7. "Does the text matter?" hypothesis sweep

The model takes an image **and** text. To answer *is the text necessary, can a
generic prompt be used*, run:

```bash
python experiments/prompt_sweep.py --image data/cats_remote.jpg --phrase cat --absent elephant \
       --out outputs/demos/prompt_sweep_cats.json
```

It runs the same image through several prompt variants (empty prompt, generic
"locate any object", bare phrase, correct template, and a phrase for an *absent*
object) and tabulates how many boxes each returns. Findings are written up in
[docs/findings.md](docs/findings.md).

### TL;DR on the prompt
- The model is **instruction-driven:** it needs *some* text. An empty prompt does
  nothing (the CLI drops to chat mode).
- A **generic** prompt (`Detect all the objects in box format.`) works without
  naming the target, but you lose control over *what* it picks.
- A **bare phrase** (`cat`) works as well as the full template. Prefer the short
  forms `Locate the {phrase}.` / `Point to: {phrase}.`; the long multi-instance
  template can collapse to a full-image box.
- It **does not hallucinate:** asking for an absent object returns `<box>None</box>`.

---

## 8. CPU vs Vulkan

```bash
./scripts/bench.sh data/cats_remote.jpg "Locate the cats."
```

On this hardware the Iris Xe has no dedicated VRAM (shared system RAM). The win
shows up in **image encoding + prompt prefill** (the matmul-heavy parts):

| Stage | CPU | Vulkan (Iris Xe) | Speed-up |
|---|---:|---:|---:|
| Image encode | 21.4 s | 4.5 s | **~4.8x** |
| Prompt eval | 14.1 tok/s | 56.4 tok/s | **~4.0x** |
| **Total wall** | **30.7 s** | **10.0 s** | **~3.1x** |

Grounding is prefill-heavy (big image, few output tokens), so **Vulkan is ~3x
faster end-to-end** with identical boxes on short outputs. On long multi-box
outputs the gap narrows (CPU wins single-token generation); see the studies. Full
tables in [docs/findings.md](docs/findings.md), [docs/dogs_report.md](docs/dogs_report.md),
and [docs/general_report.md](docs/general_report.md).

---

## 9. Demo gallery

The annotated demo images are gitignored (see the note in §3); the commands below
regenerate them under `outputs/demos/`, and the same figures are embedded in
[`docs/report.pdf`](docs/report.pdf). Each row is one `python -m locate` run:

| Task | Command | Result |
|---|---|---|
| `box`   | `--image data/cats_remote.jpg --phrase "the cats"`        | 2 boxes, one per cat |
| `box`   | `--image data/bear.jpg --phrase "the bear" --build vulkan`| tight box on the bear |
| `point` | `--image data/bear.jpg --task point --phrase "the bear's nose"` | a point on the nose |
| `box`   | `--image data/living_room.jpg --phrase "the television"` | box on the TV |
| `multi` | `--image data/street.jpg --task multi --phrase "person"` | 4 people boxed |
| `text`  | `--image data/stop_sign.jpg --task text`                 | "STOP" lettering boxed |
