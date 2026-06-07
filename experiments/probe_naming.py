#!/usr/bin/env python3
"""probe_naming.py: can a prompt make LocateAnything-3B (a) detect ALL objects in
a scene and (b) NAME each one, instead of needing a single target phrase?

The model is phrase-conditioned: the query phrase becomes the <ref> label on
every box. This script probes two prompt families on a few representative images
(vulkan build) and dumps the raw output plus the distinct labels produced:

  generic   : "find everything" phrasings (object / all objects / box format /
              "name each one"). These either label every box with the literal
              phrase or degenerate into None-loops and runaway numbering.
  vocabulary: feed the COCO-80 category list. This unlocks real per-object names
              (one <ref>category</ref> per present class, None for absent ones),
              at a large latency cost.

We judge a prompt on: #boxes returned, #distinct labels, and whether the labels
are real category names (good) vs a repeated generic token like "object" (bad).

Writes outputs/general/probe_naming.json.  Run:  python experiments/probe_naming.py
"""
from __future__ import annotations
import json, subprocess, sys, time
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from locate import config, core

BUILD = "vulkan"
PROBE_IMAGES = [
    "data/general/img_000000139099.jpg",  # crowd: 14 persons, 30 objects, 10 cats
    "data/general/img_000000246968.jpg",  # kitchen: 22 objects, 12 cats
    "data/general/img_000000000285.jpg",  # easy: single bear
]

COCO_LIST = ", ".join(config.COCO80)

# Candidate "detect everything + name it" prompts, generic first then vocabulary.
CANDIDATES = {
    "detect_object":   "Locate all the instances that matches the following description: object.",
    "detect_allobj":   "Locate all the instances that matches the following description: all objects.",
    "boxfmt_objects":  "Detect all the objects in box format.",
    "every_named":     "Locate every object in the image and name each one.",
    "detect_distinct": "Locate all the instances that matches the following description: every distinct object.",
    "boxfmt_named":    "Detect all objects in the image and give each object its name in box format.",
    "detect_coco80":   f"Locate all the instances that matches the following description: {COCO_LIST}.",
    "detect_list2":    f"Detect the following objects and put a box around each one: {COCO_LIST}.",
}


def run(image: str, prompt: str) -> dict:
    prof = config.BUILDS[BUILD]
    cmd = [str(prof["bin"]), "-m", str(config.model_path()), "--mmproj", str(config.mmproj_path()),
           "--image", image, "-p", prompt, "--temp", "0",
           "-n", str(config.DEFAULT_SAMPLING["n_predict"]),
           "-c", str(config.DEFAULT_SAMPLING["ctx_size"]), "-ngl", str(prof["ngl"])]
    t0 = time.time()
    p = subprocess.run(cmd, capture_output=True, text=True)
    wall = round(time.time() - t0, 1)
    combined = (p.stdout or "") + "\n" + (p.stderr or "")
    with Image.open(image) as im:
        w, h = im.size
    dets = core.parse_detections(combined, w, h)
    labels = [d.label for d in dets]
    return {"prompt": prompt[:80] + ("..." if len(prompt) > 80 else ""),
            "raw": (p.stdout or "").strip(), "n_box": len(dets),
            "label_counts": dict(Counter(labels)),
            "n_distinct_labels": len(set(labels)), "wall_s": wall}


if __name__ == "__main__":
    out = {}
    for img in PROBE_IMAGES:
        name = Path(img).name
        out[name] = {}
        print(f"\n######## {name} ########")
        for key, prompt in CANDIDATES.items():
            r = run(img, prompt)
            out[name][key] = r
            print(f"\n--- {key}  ({r['n_box']} boxes, {r['n_distinct_labels']} distinct labels, {r['wall_s']}s)")
            print(f"    label_counts: {r['label_counts']}")
            print(f"    raw[:300]: {r['raw'][:300]!r}")
    dest = config.OUTPUTS_DIR / "general" / "probe_naming.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(dest, "w"), indent=1)
    print(f"\n=> {dest}")
