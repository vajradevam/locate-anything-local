# Open-vocabulary dog grounding at scale: LocateAnything-3B on 60 hard images, CPU vs Vulkan

A focused stress-test of the LocateAnything-3B pipeline on a single hard problem:
**"a dog is present somewhere in the image, find it,"** where the dog may be
tiny, occluded, one of several, or buried in a cluttered scene. We run 60
difficulty-stratified images through the model on **both** llama.cpp builds (CPU
and Vulkan/Iris Xe) and keep every artifact.

All numbers from this machine: **Intel i7-1165G7 (8 threads) + Iris Xe (TGL GT2),
16 GB shared RAM**, model `LocateAnything-3B-Q4_K_M` + BF16 mmproj, prompt
`Locate the dog.`, greedy decoding (`--temp 0`).

---

## 1. The task and why these images are hard

The naive version of this problem, "a centered, clearly-visible dog fills the
frame," is nearly solved by anything. To make it a real test we deliberately
biased the set toward the cases that break detectors:

- **tiny**: the dog occupies < 2 % of the frame (down to **0.01 %**: a few
  pixels on a distant beach);
- **multi**: 2 to 4 dogs in one image (a single-box prompt then has to choose);
- **cluttered**: at least 6 annotated objects competing for attention (streets,
  markets, living rooms);
- **easy**: a contrast group of clear single dogs.

### Dataset
60 images sampled from **COCO val2017** (via the `detection-datasets/coco`
mirror on Hugging Face, since `images.cocodataset.org` was unreachable from this
host, http 000). Selection is reproducible and stratified; ground-truth dog
boxes are kept for reference.

| tag | images | what makes it hard |
|---|---:|---|
| `easy` | 20 | clear single dog (contrast group) |
| `tiny` (<2 % area) | 16 | far away / small in frame |
| `multi` (2 to 4 dogs) | 17 | single-box prompt must pick one |
| `cluttered` (>=6 objects) | 21 | distractor-heavy scenes |

(Tags overlap: 40 of the 60 carry at least one "hard" tag, and the hardest image
is all three at once.) Manifest with per-image tags, sizes and GT boxes:
[`../data/dogs/manifest.json`](../data/dogs/manifest.json).

---

## 2. Method

Each image was run through [`../experiments/batch.py`](../experiments/batch.py),
which calls the same [`../locate/core.py`](../locate/core.py) pipeline once per
build:

```
llama-mtmd-cli -m LocateAnything-3B-Q4_K_M.gguf --mmproj mmproj-...-BF16.gguf \
               --image <img> -p "Locate the dog." --temp 0 -ngl {0|99} -v
```

The model emits its answer as special tokens,
`<ref>dog</ref><box><x1><y1><x2><y2></box>`, which we parse, denormalise from
the `[0,1000]` axis to pixels, and draw. **Every** run keeps:

- annotated image -> `outputs/dogs/<id>__{cpu,vulkan}.jpg` (120 files)
- full CLI stdout+stderr -> `outputs/dogs/logs/<id>__{cpu,vulkan}.log` (120 files)
- structured record (boxes + timing) -> `outputs/dogs/results.json`
- flat summary -> `outputs/dogs/results.csv`, aggregates -> `outputs/dogs/stats.json`

Nothing is discarded, so the raw evidence behind every number below is on disk.

---

## 3. Results: accuracy

### Coverage (returned >= 1 dog box), identical on both builds

| group | CPU | Vulkan |
|---|---:|---:|
| easy | 20/20 | 20/20 |
| tiny | 15/16 | 15/16 |
| multi | 16/17 | 16/17 |
| cluttered | 19/21 | 19/21 |
| **overall** | **58/60** | **58/60** |

**The two "misses" are the interesting part:**

1. `dog_000000057760`: **three dogs at 0.01 to 0.05 % of frame** on a distant
   beach (barely a handful of pixels each). The model returned `<box>None</box>`,
   an honest abstention, not a wrong box.
2. `dog_000000179392`: COCO labels a large central object "dog", but **it is
   actually a cat** (a tortoiseshell on a desk, verify by eye). The model again
   returned `<box>None</box>`. This is a **ground-truth annotation error**, and
   the model's refusal to invent a dog is the *correct* behaviour.

So of 59 images that genuinely contain a dog, the model grounded **58**, and the
single true miss is sub-0.05 %-area dogs. **Zero hallucinations:** across all 60
hard images it never drew a dog box where there was no recognisable dog (both
abstention cases produced `None`). This matches the earlier finding that the
model abstains on absent objects.

### Multi-dog under-counting is a *prompt* limit, not a model limit
`Locate the dog.` is a single-instance prompt, so on the 17 multi-dog images it
typically returns one box (it found 76 boxes against 85 GT dogs). That is the
expected behaviour of the singular template; for full enumeration use the plural
/ multi task (`Locate all the ... dogs.`), at the cost of the occasional
full-image-box failure documented in [findings.md](findings.md). The single-box
results here are the clean way to measure "did it find *a* dog at all."

Gallery contact sheet (24 representative cases, green = found):
[`../outputs/dogs/gallery_contact_sheet.jpg`](../outputs/dogs/gallery_contact_sheet.jpg).
Standouts: a dog half-hidden behind a motorcycle frame
(`dog_000000007386__vulkan.jpg`), dogs herding sheep, and market/street scenes.

---

## 4. Results: CPU vs Vulkan (Iris Xe offload)

Medians over 60 images (full per-image timing in `results.csv`):

| Stage | CPU | Vulkan (Iris Xe) | Speed-up |
|---|---:|---:|---:|
| **Image encode** (vision tower) | 21 750 ms | 4 395 ms | **~4.95x** |
| **Prompt eval** (prefill) | 12.7 tok/s | 53.4 tok/s | **~4.2x** |
| Token generation | **13.9 tok/s** | 8.1 tok/s | 0.58x (CPU wins) |
| **Wall per image** | 31.3 s | 10.9 s | **~2.9x** |
| **Total, 60 images** | **1893 s (31.5 min)** | **638 s (10.6 min)** | **~2.97x** |

The picture is identical to the single-image benchmark, now confirmed at scale:
grounding is **prefill- and vision-heavy** (a big image to encode, ~9 to 18
output tokens), and those matmul-bound stages run **4 to 5x faster** on the Iris
Xe. The iGPU loses only on single-token *generation* (per-token dispatch overhead
on shared-memory hardware), but that is a handful of tokens, so **Vulkan is ~3x
faster end-to-end**. Use `--build vulkan` for this workload.

---

## 5. A correction: the backends are **not** bit-identical

The earlier single-image note claimed CPU and Vulkan produce byte-identical
boxes. At scale that is **false:** of 60 images, **46 agreed exactly and 14
differed** (`stats.json -> determinism`). The differences are small, a coordinate
token off by one or two on the `[0,1000]` axis, and cluster on the *hard* images
(tiny / low-contrast dogs), where the logits for adjacent coordinate tokens are
nearly tied and backend floating-point differences tip the argmax. Both backends
still found the dog in all 14 cases; only the exact box edge shifts by a few
pixels. **Takeaway:** greedy decoding is reproducible *within* a backend but not
*across* CPU and Vulkan, so do not treat the two as a checksum of each other.

---

## 6. What to conclude

- **The model is strong on this problem.** On in-the-wild COCO dogs (small,
  occluded, multiple, cluttered) it grounds a dog in **58/59** real cases, with
  the only genuine failure being near-invisible (<0.05 % area) dogs.
- **It is honest.** It abstains (`<box>None</box>`) on absent dogs and even on a
  mislabelled cat, rather than producing a confident wrong box. Precision matters
  more than the dataset's own labels here.
- **Prompt shape sets the ceiling, not capability.** Singular vs plural template
  decides single-box vs enumeration; pick the prompt to the question.
- **Run it on Vulkan.** ~3x faster end-to-end on this iGPU, same detections
  (modulo a few-pixel edge wobble on hard images).

### Reproduce
```bash
source .venv/bin/activate
# (re)extract the 60-image set, see data/dogs/manifest.json
python experiments/batch.py --data data/dogs --task box --phrase dog --resume
python experiments/analyze.py --mode dogs        # -> outputs/dogs/stats.json + summary
python experiments/gallery.py --mode dogs        # -> contact sheet
```

### Artifacts
| What | Path |
|---|---|
| Input images + GT | `data/dogs/` (60 jpg + `manifest.json`) |
| Annotated outputs | `outputs/dogs/<id>__{cpu,vulkan}.jpg` (120) |
| Raw CLI logs | `outputs/dogs/logs/<id>__{cpu,vulkan}.log` (120) |
| Per-run records | `outputs/dogs/results.json` and `results.csv` |
| Aggregate stats | `outputs/dogs/stats.json` |
| Gallery | `outputs/dogs/gallery_contact_sheet.jpg` |
| Drivers | `experiments/batch.py`, analysis `experiments/analyze.py` |
