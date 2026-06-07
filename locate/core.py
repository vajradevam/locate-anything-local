#!/usr/bin/env python3
"""core.py: run LocateAnything-3B through llama.cpp's multimodal CLI.

Pipeline:
  1. build a task prompt (see config.TASK_TEMPLATES)
  2. shell out to `llama-mtmd-cli` (either the cpu or the vulkan build)
  3. parse the special-token output: <ref>label</ref><box><x1>..<y2></box>
  4. denormalise the 0-1000 coords to pixels and draw them on the image
  5. return a structured result, plus timing pulled from llama.cpp's perf log

The language model is a plain Qwen2.5-3B (general.architecture == "qwen2"), but
the vision tower ships a custom `locateanything` projector that stock llama.cpp
rejects, so the model only loads on the yuuko-eth fork. The fork also adds a
"Parallel Box Decoding" throughput trick; the boxes themselves are ordinary
vocab tokens, so running autoregressively yields the same coordinates.

Run as a module from the project root:
  python -m locate --image data/cats_remote.jpg --phrase "the cats"
  python -m locate --image data/street.jpg --task multi --phrase "person" --build vulkan
"""
from __future__ import annotations
import argparse
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field, asdict
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import config

# --------------------------------------------------------------------------- #
# Output parsing
# --------------------------------------------------------------------------- #
# The model emits a label once, then one or more boxes for it:
#   <ref>label</ref><box><x1><y1><x2><y2></box><box>...</box>
# Points are the same with two coords: <box><x><y></box>.
# Coords are integers in normalised [0, 1000] space. We scan tokens in order and
# carry the most recent <ref> label across its sibling boxes.
_REF_RE   = re.compile(r"<ref>(.*?)</ref>")
_BOX_RE   = re.compile(r"<box>((?:<\d+>){2,})</box>")
_TOKEN_RE = re.compile(r"<ref>(.*?)</ref>|<box>((?:<\d+>){2,})</box>")
_COORD_RE = re.compile(r"<(\d+)>")
# llama.cpp perf lines on stderr, e.g.:
#   "llama_perf_context_print: prompt eval time = 1234.56 ms / 50 tokens ..."
#   "llama_perf_context_print:        eval time = 5678.90 ms / 40 runs ..."
_PERF_RE  = re.compile(r"(prompt eval time|^\s*eval time|total time|load time)\s*=\s*([\d.]+)\s*ms"
                       r"(?:\s*/\s*(\d+)\s*(tokens|runs))?", re.MULTILINE)
# vision tower timing, e.g. "image slice encoded in 4196 ms"
_ENC_RE   = re.compile(r"image\s+(?:slice\s+)?encoded in\s+([\d.]+)\s*ms")


@dataclass
class Detection:
    label: str
    norm: list[int]            # raw 0-1000 coords (len 4 = box, len 2 = point)
    pixels: list[float]        # denormalised
    kind: str                  # "box" | "point"


@dataclass
class Result:
    prompt: str
    raw_output: str
    detections: list[Detection]
    build: str
    quant: str
    image: str
    timing_ms: dict = field(default_factory=dict)
    cmd: list[str] = field(default_factory=list)

    def to_dict(self):
        return asdict(self)


def parse_detections(text: str, width: int, height: int) -> list[Detection]:
    """Extract every box/point in order, carrying the latest <ref> label."""
    dets: list[Detection] = []
    cur_label = ""
    for m in _TOKEN_RE.finditer(text):
        if m.group(1) is not None:            # a <ref>label</ref>
            cur_label = m.group(1).strip()
            continue
        coords = [int(c) for c in _COORD_RE.findall(m.group(2))]
        if len(coords) == 4:
            x1, y1, x2, y2 = coords
            px = [x1 / 1000 * width, y1 / 1000 * height,
                  x2 / 1000 * width, y2 / 1000 * height]
            dets.append(Detection(cur_label, coords, px, "box"))
        elif len(coords) == 2:
            x, y = coords
            dets.append(Detection(cur_label, coords, [x / 1000 * width, y / 1000 * height], "point"))
    return dets


def parse_timing(stderr: str) -> dict:
    out: dict = {}
    for m in _PERF_RE.finditer(stderr):
        key = m.group(1).strip().replace(" ", "_")
        out[key + "_ms"] = float(m.group(2))
        if m.group(3):
            out[key + "_" + m.group(4)] = int(m.group(3))
            # tokens/sec for convenience
            secs = float(m.group(2)) / 1000.0
            if secs > 0:
                out[key + "_tok_per_s"] = round(int(m.group(3)) / secs, 2)
    enc = _ENC_RE.search(stderr)
    if enc:
        out["image_encode_ms"] = float(enc.group(1))
    return out


# --------------------------------------------------------------------------- #
# Running the model
# --------------------------------------------------------------------------- #
def build_prompt(task: str, phrase: str | None) -> str:
    tmpl = config.TASK_TEMPLATES[task]
    return tmpl.format(phrase=phrase) if "{phrase}" in tmpl else tmpl


def run(image: str | Path,
        phrase: str | None = None,
        task: str = "box",
        build: str = "cpu",
        quant: str = config.DEFAULT_QUANT,
        threads: int | None = None,
        extra_args: list[str] | None = None,
        verbose: bool = True) -> Result:
    image = Path(image)
    profile = config.BUILDS[build]
    binary = profile["bin"]
    if not binary.exists():
        raise FileNotFoundError(f"{build} build not found: {binary}")
    mpath = config.model_path(quant)
    mmproj = config.mmproj_path()
    for p in (mpath, mmproj, image):
        if not p.exists():
            raise FileNotFoundError(p)

    prompt = build_prompt(task, phrase)

    cmd = [
        str(binary),
        "-m", str(mpath),
        "--mmproj", str(mmproj),
        "--image", str(image),
        "-p", prompt,
        "--temp", str(config.DEFAULT_SAMPLING["temp"]),
        "-n", str(config.DEFAULT_SAMPLING["n_predict"]),
        "-c", str(config.DEFAULT_SAMPLING["ctx_size"]),
        "-ngl", str(profile["ngl"]),
    ]
    if not profile.get("mmproj_offload", True):
        cmd.append("--no-mmproj-offload")
    if threads:
        cmd += ["-t", str(threads)]
    if extra_args:
        cmd += extra_args

    if verbose:
        print(f"[locate] build={build} quant={quant} task={task} prompt={prompt!r}", file=sys.stderr)
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = (time.time() - t0) * 1000

    combined = proc.stdout + "\n" + proc.stderr
    with Image.open(image) as im:
        width, height = im.size
    dets = parse_detections(combined, width, height)
    timing = parse_timing(proc.stderr)
    timing["wall_ms"] = round(wall, 1)

    if proc.returncode != 0 and not dets:
        print(proc.stderr[-2000:], file=sys.stderr)

    return Result(prompt=prompt, raw_output=proc.stdout.strip(), detections=dets,
                  build=build, quant=quant, image=str(image), timing_ms=timing, cmd=cmd)


# --------------------------------------------------------------------------- #
# Drawing
# --------------------------------------------------------------------------- #
_PALETTE = [(255, 59, 48), (52, 199, 89), (0, 122, 255), (255, 149, 0),
            (175, 82, 222), (255, 45, 85), (90, 200, 250), (255, 204, 0)]


def draw(result: Result, out_path: str | Path | None = None) -> Path:
    image = Path(result.image)
    if out_path is None:
        kind = result.detections[0].kind if result.detections else "none"
        out_path = config.OUTPUTS_DIR / f"{image.stem}__{kind}_{result.build}_{result.quant}.jpg"
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    im = Image.open(image).convert("RGB")
    d = ImageDraw.Draw(im)
    try:
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", max(14, im.width // 50))
    except Exception:
        font = ImageFont.load_default()

    for i, det in enumerate(result.detections):
        color = _PALETTE[i % len(_PALETTE)]
        label = det.label or "?"
        if det.kind == "box":
            x1, y1, x2, y2 = det.pixels
            d.rectangle([x1, y1, x2, y2], outline=color, width=3)
            tb = d.textbbox((x1, y1), label, font=font)
            d.rectangle([tb[0], tb[1] - (tb[3] - tb[1]), tb[2] + 4, tb[1]], fill=color)
            d.text((x1 + 2, y1 - (tb[3] - tb[1])), label, fill=(255, 255, 255), font=font)
        else:  # point
            x, y = det.pixels
            r = max(5, im.width // 120)
            d.ellipse([x - r, y - r, x + r, y + r], fill=color, outline=(255, 255, 255), width=2)
            d.text((x + r + 2, y - r), label, fill=color, font=font)

    im.save(out_path, quality=92)
    return out_path


# --------------------------------------------------------------------------- #
# CLI
# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser(description="Locate things in an image with LocateAnything-3B via llama.cpp")
    ap.add_argument("--image", required=True)
    ap.add_argument("--phrase", default=None, help="thing to locate (filled into the task template)")
    ap.add_argument("--task", default="box", choices=list(config.TASK_TEMPLATES))
    ap.add_argument("--build", default="cpu", choices=list(config.BUILDS))
    ap.add_argument("--quant", default=config.DEFAULT_QUANT, choices=list(config.QUANTS))
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-draw", action="store_true")
    args = ap.parse_args()

    res = run(args.image, args.phrase, args.task, args.build, args.quant, args.threads)
    print("\n=== raw output ===")
    print(res.raw_output)
    print("\n=== detections ===")
    for det in res.detections:
        print(f"  [{det.kind}] {det.label!r:30} norm={det.norm} px={[round(v) for v in det.pixels]}")
    print("\n=== timing ===")
    for k, v in res.timing_ms.items():
        print(f"  {k}: {v}")
    if not args.no_draw and res.detections:
        out = draw(res, args.out)
        print(f"\nannotated image -> {out}")


if __name__ == "__main__":
    main()
