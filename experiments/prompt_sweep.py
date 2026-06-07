#!/usr/bin/env python3
"""prompt_sweep.py: test the "does the text prompt matter?" hypotheses.

The model takes an image AND text. Is the text necessary? Can a generic prompt
be used instead of a specific phrase? This script runs a controlled matrix of
prompt variants against the same image and reports how many boxes come back and
what they are, so the hypotheses can be judged from data.

  python experiments/prompt_sweep.py --image data/cats_remote.jpg --build cpu
  python experiments/prompt_sweep.py --image data/street.jpg --phrase person --build vulkan

Hypotheses encoded below:
  H1  no text at all (empty prompt)                  -> is text required?
  H2  generic "locate everything" prompt             -> works without a phrase?
  H3  bare phrase, no instruction template           -> does the template matter?
  H4  correct task template with a specific phrase    -> the intended usage (control)
  H5  a phrase for something NOT in the image        -> does it hallucinate boxes?
"""
from __future__ import annotations
import argparse, json, subprocess, time, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from locate import config, core


def hypotheses(phrase: str, absent: str) -> list[dict]:
    return [
        {"id": "H1_empty",        "prompt": "",
         "why": "no text, so is a prompt required at all?"},
        {"id": "H2_generic_all",  "prompt": "Locate all the instances that match the following description: object.",
         "why": "generic 'any object' description, no specific phrase"},
        {"id": "H2_detect_things", "prompt": "Detect all the objects in box format.",
         "why": "open-ended detection, no phrase"},
        {"id": "H3_bare_phrase",  "prompt": phrase,
         "why": "the phrase alone, no instruction template"},
        {"id": "H4_template",     "prompt": config.TASK_TEMPLATES["box"].format(phrase=phrase),
         "why": "intended usage: task template + specific phrase (control)"},
        {"id": "H4_multi",        "prompt": config.TASK_TEMPLATES["multi"].format(phrase=phrase),
         "why": "intended usage: multi-instance template + phrase"},
        {"id": "H5_absent",       "prompt": config.TASK_TEMPLATES["box"].format(phrase=absent),
         "why": f"ask for '{absent}' which is NOT in the image, so does it hallucinate?"},
    ]


def run_variant(image, prompt, build, quant):
    profile = config.BUILDS[build]
    cmd = [
        str(profile["bin"]),
        "-m", str(config.model_path(quant)),
        "--mmproj", str(config.mmproj_path()),
        "--image", str(image),
        "-p", prompt,
        "--temp", "0.0", "-n", "1024", "-c", "8192",
        "-ngl", str(profile["ngl"]),
    ]
    if not profile.get("mmproj_offload", True):
        cmd.append("--no-mmproj-offload")
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = (time.time() - t0)
    with Image.open(image) as im:
        w, h = im.size
    dets = core.parse_detections(proc.stdout + "\n" + proc.stderr, w, h)
    return proc.stdout.strip(), dets, wall


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", required=True)
    ap.add_argument("--phrase", default="cat", help="the real thing in the image to ground")
    ap.add_argument("--absent", default="elephant", help="something NOT in the image (H5)")
    ap.add_argument("--build", default="cpu", choices=list(config.BUILDS))
    ap.add_argument("--quant", default=config.DEFAULT_QUANT, choices=list(config.QUANTS))
    ap.add_argument("--out", default=None, help="write results json here")
    args = ap.parse_args()

    print(f"# Prompt-hypothesis sweep on {args.image}  (build={args.build}, quant={args.quant})")
    print(f"# real phrase = {args.phrase!r}   absent phrase = {args.absent!r}\n")

    rows = []
    for h in hypotheses(args.phrase, args.absent):
        raw, dets, wall = run_variant(args.image, h["prompt"], args.build, args.quant)
        summary = ", ".join(f"{d.label or '?'}{d.norm}" for d in dets[:6]) or "(none)"
        rows.append({
            "id": h["id"], "why": h["why"], "prompt": h["prompt"],
            "n_boxes": sum(d.kind == "box" for d in dets),
            "n_points": sum(d.kind == "point" for d in dets),
            "detections": [{"label": d.label, "norm": d.norm, "kind": d.kind} for d in dets],
            "raw": raw, "wall_s": round(wall, 2),
        })
        print(f"## {h['id']}  ({h['why']})")
        print(f"   prompt : {h['prompt']!r}")
        print(f"   result : {len(dets)} detection(s) in {wall:.1f}s -> {summary}")
        print(f"   raw    : {raw[:160]!r}\n")

    if args.out:
        Path(args.out).write_text(json.dumps({"image": args.image, "build": args.build,
                                              "quant": args.quant, "rows": rows}, indent=2))
        print(f"-> wrote {args.out}")

    print("\n# Interpretation guide:")
    print("#  H1 boxes>0  => image alone can drive detection (text not strictly required)")
    print("#  H2 boxes>0  => a generic prompt works without naming the object")
    print("#  H3 vs H4    => whether the instruction template matters vs a bare phrase")
    print("#  H5 boxes>0  => model hallucinates boxes for absent objects (false positives)")


if __name__ == "__main__":
    main()
