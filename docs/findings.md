# Findings

All numbers from this machine: **Intel i7-1165G7 (8 threads) + Iris Xe (TGL GT2),
16 GB shared RAM**, model `LocateAnything-3B-Q4_K_M` + BF16 mmproj, greedy decoding.

---

## A. "Does the text matter? Can a generic prompt be used?"

Sweep on `data/cats_remote.jpg` (two cats + two TV remotes), run via
`experiments/prompt_sweep.py`. Re-run that script to regenerate the raw output.

| # | Prompt | Result |
|---|--------|--------|
| **H1** | `""` (empty) | **0 boxes**. An empty `-p` drops `llama-mtmd-cli` into interactive chat mode; nothing is grounded. |
| **H2a** | `Locate all the instances that match the following description: object.` | 2 boxes labelled `object` (landed on the **remotes**, not the cats) |
| **H2b** | `Detect all the objects in box format.` | boxes labelled `Remote` on the two remotes |
| **H3** | `cat` (bare word, no template) | **2 correct cat boxes** |
| **H4** | `Locate the cat.` (control) | **2 correct cat boxes** |
| **H4-multi** | `Locate all the instances that match the following description: cat.` | **1 degenerate box** `[0,0,1000,1000]` (whole image) |
| **H5** | `Locate the elephant.` (absent object) | `<box>None</box>`, so **0 boxes, no hallucination** |

**Answers to the original questions:**

1. **Is the text necessary?** **Yes, you must give an instruction.** With an empty
   prompt the CLI does not even run a grounding pass (it opens a chat prompt).
   There is no "image-only" detection mode here; the model is instruction-driven.

2. **Can a generic prompt be used instead of naming the object?** **Yes.**
   `Detect all the objects in box format.` and `Locate all ... : object.` both
   return boxes **without naming the target**, but *what* they return is the
   model's own notion of the salient object (it picked the **remotes**, not the
   cats). So a generic prompt works but is **less controllable**; if you know what
   you want, name it.

3. **Does the exact task template matter?** **Surprisingly little.** A bare noun
   (`cat`) grounded the cats just as well as the full `Locate the cat.` template.
   The verbose multi-instance template (`Locate all the instances ... : cat.`)
   actually **misfired into a full-image box** on this image, while the simple
   plural phrasing `Locate the cats.` gave two clean boxes. **Practical rule:**
   prefer the short forms, `Locate the {phrase}.` or `Point to: {phrase}.`, and
   use natural plurals for multiple instances rather than the long template.

4. **Does it hallucinate?** **No.** Asking for an object that is not there returns
   `<box>None</box>` (zero detections), a good sign for precision.

---

## B. CPU vs Vulkan (Iris Xe offload)

Same task (`Locate the cats.`), `scripts/bench.sh`, verbose timings:

| Stage | CPU build | Vulkan (Iris Xe) | Speed-up |
|---|---:|---:|---:|
| **Image encode** (vision tower) | 21 421 ms | 4 469 ms | **~4.8x** |
| **Prompt eval** (prefill, 406 tok) | 14.1 tok/s | 56.4 tok/s | **~4.0x** |
| Token generation (18 tok) | 12.3 tok/s | 7.9 tok/s | 0.64x (CPU wins) |
| **Total wall** | **30.7 s** | **10.0 s** | **~3.1x** |

**Why Vulkan wins here:** grounding is a **prefill-heavy, vision-heavy** workload,
a big image to encode and only ~18 output tokens. The expensive parts (image
encode + prompt prefill, the matmul-bound stages) run **3-5x faster** on the Iris
Xe. The one place the iGPU loses is single-token *generation* (per-token dispatch
overhead on shared-memory hardware), but that is only 18 tokens (~2 s either way),
so it is noise. Net: **~3x faster end-to-end on Vulkan** for this task.

The Iris Xe has no dedicated VRAM (it reported `8879 MiB free` from shared system
RAM), so the win is compute-throughput, not memory-bandwidth, and it is real.

**Recommendation:** use the **Vulkan build (`--build vulkan`)** for grounding. It
is ~3x faster overall on this hardware with identical (deterministic) boxes.

---

## C. Misc observations

- The load-time warning `control token '<ref>' is not marked as EOG` is harmless;
  the box/ref tokens just are not end-of-generation markers.
- Boxes are **deterministic within a backend** at `--temp 0`. (On a single image
  CPU and Vulkan agreed byte-for-byte, but at scale they diverge by a coordinate
  token or two on hard images; see `dogs_report.md` section 5 and
  `general_report.md` section 6.)
- Output is the raw box tokens; the model never emits prose, so parsing is just
  the two regexes in `locate/core.py`.
