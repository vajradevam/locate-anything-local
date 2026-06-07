#!/usr/bin/env python3
"""gallery.py: build a contact sheet of representative results (vulkan
annotations), one cell per image with its tag + object/box counts, so the
writeup has a single visual. Picks a spread across difficulty tags.

  python experiments/gallery.py --mode general
  python experiments/gallery.py --mode dogs
"""
from __future__ import annotations
import argparse, json, math, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image, ImageDraw, ImageFont
from locate import config

TAGS = {
    "general": ["easy", "moderate", "cluttered", "crowd", "tiny", "diverse"],
    "dogs": ["easy", "tiny", "multi", "cluttered"],
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["general", "dogs"])
    ap.add_argument("--per-tag", type=int, default=4)
    ap.add_argument("--max-cells", type=int, default=24)
    args = ap.parse_args()

    out_dir = config.OUTPUTS_DIR / args.mode
    man = {m["file"]: m for m in json.load(open(config.DATA_DIR / args.mode / "manifest.json"))}
    res = json.load(open(out_dir / "results.json"))
    ndet = {(Path(r["image"]).name, r["build"]): r["n_det"] for r in res}

    picked, seen = [], set()
    for t in TAGS[args.mode]:
        cands = sorted(f for f, m in man.items() if t in m["tags"] and f not in seen)
        for f in cands[: args.per_tag]:
            if f not in seen:
                seen.add(f); picked.append(f)
    picked = picked[: args.max_cells]

    cols = 4
    rows = math.ceil(len(picked) / cols)
    cell = 320
    W, H = cols * cell, rows * cell
    sheet = Image.new("RGB", (W, H), (20, 20, 20))
    draw = ImageDraw.Draw(sheet)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 16)
    except Exception:
        font = ImageFont.load_default()

    for i, f in enumerate(picked):
        stem = Path(f).stem
        ann = out_dir / f"{stem}__vulkan.jpg"
        if not ann.exists():
            ann = config.DATA_DIR / args.mode / f
        im = Image.open(ann).convert("RGB")
        im.thumbnail((cell - 8, cell - 36))
        cx, cy = (i % cols) * cell, (i // cols) * cell
        sheet.paste(im, (cx + 4, cy + 4))
        m = man[f]
        tag = "/".join(m["tags"][:2])
        n = ndet.get((f, "vulkan"), "?")
        cap = f"{tag}  obj{m['n_obj']}  pred{n}"
        draw.text((cx + 6, cy + cell - 26), cap, fill=(0, 255, 120), font=font)

    dest = out_dir / "gallery_contact_sheet.jpg"
    sheet.save(dest, quality=90)
    print(f"wrote {dest}  ({len(picked)} cells)")


if __name__ == "__main__":
    main()
