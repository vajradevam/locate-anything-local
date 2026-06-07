#!/usr/bin/env python3
"""extract_general.py: sample 60 difficulty-stratified GENERAL images from COCO
val2017 (via the detection-datasets/coco HF parquet mirror, since
images.cocodataset.org is unreachable from this host).

Unlike data/dogs (single category), this set is for general all-object
detection: every annotated object of every category is kept as ground truth, so
we can later ask "did the model find and name everything?".

Difficulty tags (overlapping):
  easy      <= 3 objects, biggest object >= 8% of frame   (clean baseline)
  moderate  4..8 objects
  cluttered >= 10 objects                                  (distractor-heavy)
  crowd     >= 5 persons                                   (the "4 people all
                                                            labelled person" case)
  tiny      has an object < 0.5% of frame                  (small-object recall)
  diverse   >= 6 distinct categories                       (vocabulary breadth)

Writes:
  data/general/img_<12-digit-id>.jpg      (60 images)
  data/general/manifest.json              per-image: tags, sizes, GT objects

Run from the project root:  python experiments/extract_general.py
"""
from __future__ import annotations
import io, json, sys
from pathlib import Path
from collections import Counter

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pyarrow.parquet as pq
from huggingface_hub import HfFileSystem
from PIL import Image

from locate import config

COCO80 = config.COCO80

OUT = config.DATA_DIR / "general"
OUT.mkdir(parents=True, exist_ok=True)
SHARDS = [
    "datasets/detection-datasets/coco/data/val-00000-of-00002-c4f2e391ee4aba11.parquet",
    "datasets/detection-datasets/coco/data/val-00001-of-00002-7af5414a3b178949.parquet",
]


def tags_for(objs, w, h):
    frame = float(w * h)
    n = len(objs["category"])
    cats = objs["category"]
    areas = [a for a in objs["area"]]
    n_person = sum(1 for c in cats if c == 0)
    n_distinct = len(set(cats))
    biggest = max((a / frame for a in areas), default=0.0)
    smallest = min((a / frame for a in areas), default=1.0)
    tags = []
    if n <= 3 and biggest >= 0.08:           tags.append("easy")
    if 4 <= n <= 8:                           tags.append("moderate")
    if n >= 10:                               tags.append("cluttered")
    if n_person >= 5:                         tags.append("crowd")
    if smallest < 0.005:                      tags.append("tiny")
    if n_distinct >= 6:                       tags.append("diverse")
    return tags, n, n_person, n_distinct, round(biggest, 4), round(smallest, 5)


def scan():
    """Cheap pass: read only metadata columns, collect candidates per stratum."""
    fs = HfFileSystem()
    rows = []
    for sh in SHARDS:
        pf = pq.ParquetFile(sh, filesystem=fs)
        for b in pf.iter_batches(columns=["image_id", "width", "height", "objects"], batch_size=512):
            for r in b.to_pylist():
                o = r["objects"]
                if not o["category"]:
                    continue
                tags, n, npr, ndist, big, small = tags_for(o, r["width"], r["height"])
                if not tags:
                    continue
                rows.append({
                    "image_id": r["image_id"], "width": r["width"], "height": r["height"],
                    "shard": sh, "tags": tags, "n_obj": n, "n_person": npr,
                    "n_distinct": ndist, "biggest_frac": big, "smallest_frac": small,
                    "objects": o,
                })
    return rows


# target counts per primary stratum (overlap allowed; we fill greedily)
QUOTA = {"easy": 12, "moderate": 12, "cluttered": 14, "crowd": 8, "tiny": 8, "diverse": 6}


def pick(rows):
    # deterministic spread: sort each stratum by image_id, round-robin fill toward
    # quota while avoiding duplicate images.
    chosen, seen = [], set()
    buckets = {k: sorted((r for r in rows if k in r["tags"]), key=lambda r: r["image_id"])
               for k in QUOTA}
    # space picks across each bucket so we do not grab 12 near-identical neighbours
    for tag, q in QUOTA.items():
        b = buckets[tag]
        if not b:
            continue
        step = max(1, len(b) // q)
        taken = 0
        for i in range(0, len(b), step):
            if taken >= q:
                break
            r = b[i]
            if r["image_id"] in seen:
                continue
            seen.add(r["image_id"]); chosen.append(r); taken += 1
    # top up to exactly 60 from any remaining tagged rows (prefer multi-tag/hard)
    if len(chosen) < 60:
        extra = sorted((r for r in rows if r["image_id"] not in seen),
                       key=lambda r: (-len(r["tags"]), r["image_id"]))
        for r in extra:
            if len(chosen) >= 60:
                break
            seen.add(r["image_id"]); chosen.append(r)
    return chosen[:60]


def fetch_and_write(chosen):
    """Second pass: pull image bytes only for chosen ids, per shard."""
    fs = HfFileSystem()
    want = {}
    for r in chosen:
        want.setdefault(r["shard"], set()).add(r["image_id"])
    by_id = {r["image_id"]: r for r in chosen}
    manifest = []
    for sh, ids in want.items():
        pf = pq.ParquetFile(sh, filesystem=fs)
        for b in pf.iter_batches(columns=["image_id", "image"], batch_size=256):
            for r in b.to_pylist():
                iid = r["image_id"]
                if iid not in ids:
                    continue
                meta = by_id[iid]
                im = Image.open(io.BytesIO(r["image"]["bytes"])).convert("RGB")
                fn = f"img_{iid:012d}.jpg"
                im.save(OUT / fn, quality=92)
                o = meta["objects"]
                gt = [{"cat": COCO80[c], "cat_id": int(c),
                       "xyxy": [round(float(v), 1) for v in box]}
                      for c, box in zip(o["category"], o["bbox"])]
                manifest.append({
                    "file": fn, "image_id": iid,
                    "width": meta["width"], "height": meta["height"],
                    "n_obj": meta["n_obj"], "n_person": meta["n_person"],
                    "n_distinct_cat": meta["n_distinct"],
                    "biggest_frac": meta["biggest_frac"], "smallest_frac": meta["smallest_frac"],
                    "tags": meta["tags"],
                    "gt_categories": dict(Counter(COCO80[c] for c in o["category"])),
                    "gt_objects": gt,
                })
    manifest.sort(key=lambda m: m["image_id"])
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=1))
    return manifest


if __name__ == "__main__":
    print("scanning val shards (metadata only)...")
    rows = scan()
    print(f"  {len(rows)} candidate images carry >=1 difficulty tag")
    chosen = pick(rows)
    print(f"  selected {len(chosen)} images")
    man = fetch_and_write(chosen)
    tagc = Counter(t for m in man for t in m["tags"])
    print(f"wrote {len(man)} images + manifest to {OUT}")
    print("tag coverage:", dict(tagc))
    print("total GT objects:", sum(m["n_obj"] for m in man),
          "| distinct categories present:",
          len({c for m in man for c in m["gt_categories"]}))
