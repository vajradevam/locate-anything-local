#!/usr/bin/env python3
"""batch.py: run a whole image set through LocateAnything-3B on one or more
llama.cpp builds, keeping every artifact for a technical writeup.

The same runner drives both studies; the prompt is chosen by --task + --phrase:

  # single-target "find the dog" study (box template, phrase "dog")
  python experiments/batch.py --data data/dogs --task box --phrase dog

  # class-agnostic "find every object" study (detect template, phrase "object")
  python experiments/batch.py --data data/general --task detect --phrase object

Outputs land under outputs/<dataset-name>/ (e.g. outputs/dogs, outputs/general):
  <stem>__<build>.jpg          annotated image (model boxes)
  logs/<stem>__<build>.log     full stdout+stderr from llama-mtmd-cli
  results.json                 one record per (image, build): detections + timing
  results.csv                  flat summary for quick analysis

Resumable: a run whose record exists and whose .log is on disk is skipped with
--resume. Re-run to fill gaps.
"""
from __future__ import annotations
import argparse, json, csv, subprocess, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from PIL import Image
from locate import config, core


def run_one(image: Path, build: str, prompt: str, quant: str, out_dir: Path, logs_dir: Path) -> dict:
    profile = config.BUILDS[build]
    binary = profile["bin"]
    mpath, mmproj = config.model_path(quant), config.mmproj_path()
    cmd = [str(binary), "-m", str(mpath), "--mmproj", str(mmproj),
           "--image", str(image), "-p", prompt,
           "--temp", str(config.DEFAULT_SAMPLING["temp"]),
           "-n", str(config.DEFAULT_SAMPLING["n_predict"]),
           "-c", str(config.DEFAULT_SAMPLING["ctx_size"]),
           "-ngl", str(profile["ngl"]), "-v"]          # -v so perf timings print
    if not profile.get("mmproj_offload", True):
        cmd.append("--no-mmproj-offload")

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    wall = round((time.time() - t0) * 1000, 1)
    combined = (proc.stdout or "") + "\n=== STDERR ===\n" + (proc.stderr or "")

    stem = image.stem
    (logs_dir / f"{stem}__{build}.log").write_text(combined)

    with Image.open(image) as im:
        w, h = im.size
    dets = core.parse_detections(combined, w, h)
    timing = core.parse_timing(proc.stderr or "")
    timing["wall_ms"] = wall

    res = core.Result(prompt=prompt, raw_output=(proc.stdout or "").strip(),
                      detections=dets, build=build, quant=quant, image=str(image),
                      timing_ms=timing, cmd=cmd)
    out_img = out_dir / f"{stem}__{build}.jpg"
    if dets:
        core.draw(res, out_img)
    else:
        # still save a copy so the gallery has every image, even 0-detection ones
        Image.open(image).convert("RGB").save(out_img, quality=90)

    rec = res.to_dict()
    rec["returncode"] = proc.returncode
    rec["n_det"] = len(dets)
    rec["out_image"] = str(out_img)
    rec["log"] = str(logs_dir / f"{stem}__{build}.log")
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/general", help="directory of input .jpg images")
    ap.add_argument("--task", default="box", choices=list(config.TASK_TEMPLATES))
    ap.add_argument("--phrase", default="object", help="phrase filled into the task template")
    ap.add_argument("--builds", nargs="+", default=["cpu", "vulkan"], choices=list(config.BUILDS))
    ap.add_argument("--quant", default=config.DEFAULT_QUANT, choices=list(config.QUANTS))
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--resume", action="store_true", help="skip runs whose log already exists")
    args = ap.parse_args()

    data_dir = Path(args.data)
    out_dir = config.OUTPUTS_DIR / data_dir.name
    logs_dir = out_dir / "logs"
    out_dir.mkdir(parents=True, exist_ok=True)
    logs_dir.mkdir(parents=True, exist_ok=True)

    prompt = core.build_prompt(args.task, args.phrase)
    print(f"data: {data_dir}  ->  outputs: {out_dir}", file=sys.stderr)
    print(f"prompt: {prompt!r}", file=sys.stderr)

    images = sorted(data_dir.glob("*.jpg"))
    if args.limit:
        images = images[: args.limit]
    results_path = out_dir / "results.json"
    results = []
    if results_path.exists():
        try:
            results = json.loads(results_path.read_text())
        except Exception:
            results = []
    done = {(r["image"], r["build"]) for r in results}

    total = len(images) * len(args.builds)
    i = 0
    for build in args.builds:
        for img in images:
            i += 1
            key = (str(img), build)
            log_exists = (logs_dir / f"{img.stem}__{build}.log").exists()
            if args.resume and key in done and log_exists:
                print(f"[{i}/{total}] skip {img.name} [{build}] (done)", file=sys.stderr)
                continue
            print(f"[{i}/{total}] {img.name} [{build}] ...", file=sys.stderr, flush=True)
            try:
                rec = run_one(img, build, prompt, args.quant, out_dir, logs_dir)
            except Exception as e:
                print(f"   ERROR {e}", file=sys.stderr)
                continue
            # replace any prior record for this key, then save incrementally
            results = [r for r in results if (r["image"], r["build"]) != key]
            results.append(rec)
            results_path.write_text(json.dumps(results, indent=1))
            t = rec["timing_ms"]
            print(f"   -> {rec['n_det']} det, wall={t.get('wall_ms')}ms "
                  f"enc={t.get('image_encode_ms', '?')}ms", file=sys.stderr)

    # flat CSV summary
    with open(out_dir / "results.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["file", "build", "n_det", "labels", "wall_ms", "image_encode_ms",
                     "prompt_eval_tok_per_s", "eval_tok_per_s"])
        for r in sorted(results, key=lambda r: (r["image"], r["build"])):
            t = r["timing_ms"]
            labels = "|".join(sorted({d["label"] for d in r["detections"]}))
            wr.writerow([Path(r["image"]).name, r["build"], r["n_det"], labels,
                         t.get("wall_ms"), t.get("image_encode_ms"),
                         t.get("prompt_eval_time_tok_per_s"), t.get("eval_time_tok_per_s")])
    print(f"\nDONE. {len(results)} records -> {results_path}", file=sys.stderr)


if __name__ == "__main__":
    main()
