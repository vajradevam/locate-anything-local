# General object detection with LocateAnything-3B: can a grounding SLM "find everything and name it"?

A companion study to the single-target (dog) run. Here we ask the harder,
open-ended question: given **no** target phrase, *"just find all the objects"*,
how well does a 3-billion-parameter grounding model do, and **can a prompt make
it name each object** rather than emit one generic label? We run 60
difficulty-stratified general scenes through the model on **both** llama.cpp
builds (CPU and Vulkan/Iris Xe) and keep every artifact.

All numbers from this machine: **Intel i7-1165G7 (8 threads) + Iris Xe (TGL GT2),
16 GB shared RAM**, model `LocateAnything-3B-Q4_K_M` + BF16 mmproj, greedy
decoding (`--temp 0`).

**Headline:** the model is a *specific-target* tool, not a general detector.
Pointed at a named thing it is excellent (see the dog study: 58/60). Asked to
"find every object" with a generic prompt it collapses to roughly **one box per
image** and recalls only **~11 to 12 %** of the objects actually present. And it
**never volunteers names:** with a generic prompt every box is labelled
`object`; to get real names you must hand it a vocabulary, which is 4 to 8x
slower and less stable. This is the expected shape for a small model: deploy it
on a narrow task, not on open-ended "detect-and-label-the-world".

---

## 1. The task and the dataset

Two questions, one run:

1. **Detection:** with a single class-agnostic prompt
   `Locate all the instances that matches the following description: object.`,
   how many of the real objects does the model localise?
2. **Naming:** can the prompt make the model *name* each object (the earlier
   observation: four people in a frame were all boxed but all labelled
   `person`)? Section 5 is a dedicated prompt experiment.

### Dataset: 60 general scenes
Sampled from **COCO val2017** (via the `detection-datasets/coco` Hugging Face
mirror, since `images.cocodataset.org` is unreachable from this host). Unlike the
dog set, **every** annotated object of **every** category is kept as ground
truth: **675 GT objects across 69 of the 80 COCO categories**. Stratified by
difficulty (tags overlap):

| tag | images | what it stresses |
|---|---:|---|
| `easy` | 12 | <=3 objects, one large subject (clean baseline) |
| `moderate` | 14 | 4 to 8 objects |
| `cluttered` | 31 | >=10 objects (distractor-heavy) |
| `crowd` | 18 | >=5 people (the "4 people all = person" case) |
| `tiny` | 48 | contains an object <0.5 % of frame |
| `diverse` | 16 | >=6 distinct categories |

Manifest with per-image tags, sizes, full GT objects + boxes:
[`../data/general/manifest.json`](../data/general/manifest.json).

---

## 2. Method

Each image is run once per build through
[`../experiments/batch.py`](../experiments/batch.py):

```
llama-mtmd-cli -m LocateAnything-3B-Q4_K_M.gguf --mmproj mmproj-...-BF16.gguf \
   --image <img> -p "Locate all the instances that matches the following description: object." \
   --temp 0 -ngl {0|99} -v
```

The model emits `<ref>object</ref><box><x1><y1><x2><y2></box>...`; we parse,
denormalise the `[0,1000]` coords to pixels, and draw. We score detection by
**greedy IoU matching** of predicted boxes against **all** GT objects (labels
ignored, since every prediction is `object`): `recall@0.5` = fraction of GT
objects covered by a prediction at IoU >= 0.5, `precision@0.5` = fraction of
predictions that hit a GT. Every run keeps:

- annotated image -> `outputs/general/<id>__{cpu,vulkan}.jpg` (120 files)
- full CLI stdout+stderr -> `outputs/general/logs/<id>__{cpu,vulkan}.log` (120 files)
- records + aggregates -> `outputs/general/results.json`, `results.csv`, `stats.json`

Nothing is discarded.

---

## 3. Results: detection capability

Identical methodology on both builds; numbers are near-identical, so detection is
build-independent (timing is not, see section 4).

| metric | CPU | Vulkan |
|---|---:|---:|
| Coverage (returned >=1 box) | **60/60** | **60/60** |
| **recall@0.5** (of 675 GT objects) | **0.111** | **0.121** |
| precision@0.5 | 0.065 | 0.071 |
| median boxes / image | **1.0** | **1.0** |
| median (pred - GT) count error | **-7** | **-7** |
| distinct labels emitted | **1** (`object`) | **1** (`object`) |

### What the model actually does
- On a **clean single-subject** image it is excellent: e.g. the lone bear
  (`img_000000000285`) -> one box at **IoU 0.98** against GT. `easy`-tag recall is
  the best group (0.31 CPU / 0.35 Vulkan).
- On **dense scenes it does not enumerate.** The median output is **one box**,
  so a 30-object street scene gets a single `object` box. Recall on
  `cluttered` / `crowd` / `diverse` collapses to **~0.09**.
- Behaviour is **bimodal**, not just "one box": a minority of busy images make it
  *spray* many loose boxes (total predictions 1148 > 675 GT), but those boxes are
  small and mis-aligned, so **precision stays ~7 %** either way. It either
  under-commits (1 coarse box) or over-segments (many imprecise boxes); it rarely
  produces the *correct* set.

Recall@0.5 by difficulty (Vulkan):

| easy | moderate | cluttered | crowd | tiny | diverse |
|---:|---:|---:|---:|---:|---:|
| 0.346 | 0.215 | 0.099 | 0.096 | 0.116 | 0.095 |

The gradient is the whole story: clean -> decent, complex -> poor. Contrast the
dog study, where a **named** target was found in **58/60** of the same kind of
hard scenes. The capability is there; a generic prompt just cannot unlock it.

Gallery (24 cells, green caption = tag/GT/pred counts):
[`../outputs/general/gallery_contact_sheet.jpg`](../outputs/general/gallery_contact_sheet.jpg).

---

## 4. Results: CPU vs Vulkan (Iris Xe offload)

| Stage | CPU | Vulkan (Iris Xe) | Speed-up |
|---|---:|---:|---:|
| **Image encode** (vision tower) | 23 168 ms | 4 472 ms | **~5.18x** |
| **Prompt eval** (prefill) | 12.3 tok/s | 51.8 tok/s | **~4.2x** |
| **Wall per image** (median) | 35 864 ms | 11 422 ms | **~3.1x** |
| **Total, 60 images** | **2624 s (43.7 min)** | **1535 s (25.6 min)** | **~1.71x** |

The vision/prefill stages are **4 to 5x faster** on the iGPU, exactly as in the
dog study. But the **end-to-end** speed-up here is only **1.71x**, well below the
dog run's 2.97x. The reason is informative: the `object` prompt makes the model
*generate more tokens* on busy images (the box-spray cases), and single-token
generation is the one stage where CPU beats the iGPU. So on the heaviest images
Vulkan's encode win is partly eaten back by its slower generation; the median
still favours Vulkan ~3x, but the totals converge. **Use Vulkan**, but know that
output length, not just image size, drives latency here.

---

## 5. The naming question: can the prompt make it name objects?

This was the motivating observation: four people in one frame were all boxed and
all labelled `person`. **Why?** Because LocateAnything is **phrase-conditioned:**
the text you pass *becomes* the `<ref>` label for every box it returns. It grounds
what you name; it does not name what it grounds. We probed two prompt families on
representative images (raw outputs in
[`../outputs/general/probe_naming.json`](../outputs/general/probe_naming.json)):

| prompt strategy | behaviour | names? |
|---|---|---|
| `...description: object.` (used in section 3) | multi-box, **every box labelled `object`** | no, generic |
| `...description: all objects.` / `every distinct object.` | multi-box, **whole phrase is the label** | no, generic |
| `Detect all the objects in box format.` | **degenerates**, numbered `1,2,...,196`, runaway | no |
| `...name each one.` / `...give each its name.` | **degenerates**, `None`-loops, hallucinated `watermelon` | no |
| **`Detect the following objects ... : <80-category list>.`** | **one `<ref>` per present category**, absent categories -> `None` | **yes, real names** |

So the answer is: **yes, but only by handing the model the vocabulary.** Feeding
the COCO-80 category list as the prompt turns it into an open-vocabulary detector
that labels each box with its true class and *abstains* (`None`) on absent
classes, with no hallucination:

- crowd scene -> `person x20, bottle x6, cup, chair` (4 real names)
- kitchen scene -> `person, bottle x11, wine glass x2, bowl x3, chair, potted plant,
  microwave, oven` (8 real names)
- lone bear -> `bear`

The cost is real: the 80-category prompt runs **~80 to 100 s/image** (vs 11 to 35
s for the generic prompt) because the model must emit a `<ref>...</ref><box>None</box>`
for every absent category, and it occasionally collapses the list into a single
ref. That is why section 3 uses the cheap generic prompt for the capability sweep
and the vocabulary prompt is documented here rather than run across all 120; it is
the right tool *when you already know the label set*, which is the point: **naming
is a supervised, vocabulary-driven act for this model, not an emergent one.**

For the "4 people" case specifically: with a vocabulary the four are still all
`person` (that *is* their correct name), but a dog beside them becomes `dog`, a
bag becomes `handbag`, and so on. The model distinguishes object *types* by name;
it does not invent per-instance descriptions ("man in red"), and trying to force
that breaks it.

---

## 6. A note on determinism

As in the dog study, CPU and Vulkan are **not** bit-identical: **32/60 images
agreed exactly, 28 differed** (`stats.json -> determinism`). The divergence is
higher than the dog run's 14/60, expected, because longer multi-box outputs give
more coordinate tokens where backend floating-point differences can tip a
near-tied argmax. Greedy decoding is reproducible *within* a backend, not
*across* CPU and Vulkan.

---

## 7. What to conclude

- **A 3B grounding model is a scalpel, not a dragnet.** Named target -> 58/60
  (dog study). Open-ended "find every object" -> ~11 % recall, one box per image.
  Same model, same hard images; the only difference is whether the task is
  specified. Deploy it on the specific task.
- **It grounds what you name and names what you give it.** Generic prompt -> every
  box is `object`. Per-object names require feeding a vocabulary, which works
  cleanly (and abstains honestly) but costs 4 to 8x the latency. Asking it to
  invent names unprompted destabilises it.
- **Run it on Vulkan**, but remember the end-to-end win (1.71x) is smaller than on
  short-output tasks (2.97x) because generation length matters and CPU wins token
  generation.

### Reproduce
```bash
source .venv/bin/activate
python experiments/extract_general.py                          # 60 stratified scenes -> data/general/
python experiments/batch.py --data data/general --task detect --phrase object --resume   # 120 runs, resumable
python experiments/analyze.py --mode general                   # -> outputs/general/stats.json
python experiments/gallery.py --mode general                   # -> contact sheet
python experiments/probe_naming.py                             # the naming prompt experiment
```

### Artifacts
| What | Path |
|---|---|
| Input images + full GT | `data/general/` (60 jpg + `manifest.json`) |
| Annotated outputs | `outputs/general/<id>__{cpu,vulkan}.jpg` (120) |
| Raw CLI logs | `outputs/general/logs/<id>__{cpu,vulkan}.log` (120) |
| Per-run records | `outputs/general/results.json` and `results.csv` |
| Aggregate stats | `outputs/general/stats.json` |
| Naming probe | `outputs/general/probe_naming.json` |
| Gallery | `outputs/general/gallery_contact_sheet.jpg` |
| Drivers | `experiments/batch.py`, `experiments/analyze.py`, `experiments/probe_naming.py` |
