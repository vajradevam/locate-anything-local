#!/usr/bin/env python3
"""analyze.py: aggregate a batch run into stats for the writeup.

Two modes, selected with --mode:

  general : class-agnostic "object" prompt, so we measure DETECTION capability.
            coverage, recall@0.5 / precision@0.5 (greedy IoU match of predicted
            boxes vs ALL GT objects, labels ignored), counting, distinct labels,
            per-tag recall, determinism, and cpu/vulkan timing.

  dogs    : single-target "Locate the dog." prompt, so we measure whether a dog
            was found at all. coverage by build x difficulty tag, the misses,
            multi-dog under-counting, determinism, and cpu/vulkan timing.

Reads  outputs/<mode>/results.json  and  data/<mode>/manifest.json
Writes outputs/<mode>/stats.json    and prints a summary.

  python experiments/analyze.py --mode general
  python experiments/analyze.py --mode dogs
"""
from __future__ import annotations
import argparse, json, statistics as st, sys
from collections import defaultdict, Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from locate import config

TAGS_GENERAL = ["easy", "moderate", "cluttered", "crowd", "tiny", "diverse"]
TAGS_DOGS = ["easy", "tiny", "multi", "cluttered"]


# --------------------------------------------------------------------------- #
# Shared helpers
# --------------------------------------------------------------------------- #
def med(xs):
    xs = [x for x in xs if x is not None]
    return round(st.median(xs), 1) if xs else None


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(sum(xs) / len(xs), 1) if xs else None


def iou(a, b):
    ax1, ay1, ax2, ay2 = a; bx1, by1, bx2, by2 = b
    ix1, iy1 = max(ax1, bx1), max(ay1, by1)
    ix2, iy2 = min(ax2, bx2), min(ay2, by2)
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0:
        return 0.0
    ua = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / ua if ua > 0 else 0.0


def match(preds, gts, thr=0.5):
    """greedy one-to-one IoU match; returns (#matched_gt, #matched_pred)."""
    pairs = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            v = iou(p, g)
            if v >= thr:
                pairs.append((v, pi, gi))
    pairs.sort(reverse=True)
    up, ug = set(), set()
    for v, pi, gi in pairs:
        if pi in up or gi in ug:
            continue
        up.add(pi); ug.add(gi)
    return len(ug), len(up)


def load(mode):
    out_dir = config.OUTPUTS_DIR / mode
    res = json.load(open(out_dir / "results.json"))
    man = {m["file"]: m for m in json.load(open(config.DATA_DIR / mode / "manifest.json"))}
    by = defaultdict(dict)
    for r in res:
        by[Path(r["image"]).name][r["build"]] = r
    return out_dir, res, man, by


def determinism(by, builds):
    if len(builds) < 2:
        return None
    a, b = builds[0], builds[1]
    ident = differ = 0; differ_files = []
    for fn, bd in by.items():
        if a in bd and b in bd:
            ca = [d["norm"] for d in bd[a]["detections"]]
            cb = [d["norm"] for d in bd[b]["detections"]]
            if ca == cb:
                ident += 1
            else:
                differ += 1; differ_files.append(fn)
    return {"pair": [a, b], "identical": ident, "differ": differ, "differ_files": differ_files}


def timing_block(res, builds):
    def t(build, key):
        return [r["timing_ms"].get(key) for r in res if r["build"] == build]
    out = {}
    for b in builds:
        out[b] = {
            "wall_ms_med": med(t(b, "wall_ms")),
            "wall_ms_mean": mean(t(b, "wall_ms")),
            "image_encode_ms_med": med(t(b, "image_encode_ms")),
            "prefill_tok_s_med": med(t(b, "prompt_eval_time_tok_per_s")),
            "gen_tok_s_med": med(t(b, "eval_time_tok_per_s")),
            "total_wall_s": round(sum(v for v in t(b, "wall_ms") if v) / 1000, 1),
        }
    if len(builds) >= 2:
        a, b = builds[0], builds[1]
        ta, tb = out[a], out[b]
        if ta["total_wall_s"] and tb["total_wall_s"]:
            out["wall_speedup_%s_over_%s" % (a, b)] = round(ta["total_wall_s"] / tb["total_wall_s"], 2)
        if ta["image_encode_ms_med"] and tb["image_encode_ms_med"]:
            out["encode_speedup"] = round(ta["image_encode_ms_med"] / tb["image_encode_ms_med"], 2)
    return out


# --------------------------------------------------------------------------- #
# General mode: class-agnostic detection capability
# --------------------------------------------------------------------------- #
def analyze_general(out_dir, res, man, by):
    builds = sorted({r["build"] for r in res})
    stats = {"n_images": len(by), "builds": builds, "prompt": res[0]["prompt"]}

    per_build = {}
    for b in builds:
        cov = [0, 0]
        tot_gt = tot_pred = matched_gt = matched_pred = 0
        by_tag = {t: {"cov": [0, 0], "gt": 0, "pred": 0, "matched_gt": 0} for t in TAGS_GENERAL}
        labels = Counter()
        count_err = []   # pred - gt per image
        for fn, bd in by.items():
            if b not in bd:
                continue
            r = bd[b]; m = man[fn]
            preds = [d["pixels"] for d in r["detections"] if d["kind"] == "box"]
            gts = [o["xyxy"] for o in m["gt_objects"]]
            mg, mp = match(preds, gts)
            cov[1] += 1; cov[0] += 1 if preds else 0
            tot_gt += len(gts); tot_pred += len(preds)
            matched_gt += mg; matched_pred += mp
            count_err.append(len(preds) - len(gts))
            for d in r["detections"]:
                labels[d["label"]] += 1
            for t in m["tags"]:
                by_tag[t]["cov"][1] += 1
                by_tag[t]["cov"][0] += 1 if preds else 0
                by_tag[t]["gt"] += len(gts)
                by_tag[t]["pred"] += len(preds)
                by_tag[t]["matched_gt"] += mg
        per_build[b] = {
            "coverage": cov,
            "total_gt": tot_gt, "total_pred": tot_pred,
            "recall@0.5": round(matched_gt / tot_gt, 3) if tot_gt else None,
            "precision@0.5": round(matched_pred / tot_pred, 3) if tot_pred else None,
            "median_pred_per_img": med([by[fn][b]["n_det"] for fn in by if b in by[fn]]),
            "median_count_error": med(count_err),
            "distinct_labels": len(labels),
            "label_counts": dict(labels.most_common(8)),
            "by_tag": {t: {
                "coverage": by_tag[t]["cov"],
                "recall@0.5": round(by_tag[t]["matched_gt"] / by_tag[t]["gt"], 3) if by_tag[t]["gt"] else None,
                "gt": by_tag[t]["gt"], "pred": by_tag[t]["pred"],
            } for t in TAGS_GENERAL},
        }
    stats["detection"] = per_build
    det = determinism(by, builds)
    if det:
        stats["determinism"] = det
    stats["timing"] = timing_block(res, builds)

    json.dump(stats, open(out_dir / "stats.json", "w"), indent=1)

    print(f"images: {stats['n_images']}  prompt: {stats['prompt']!r}\n")
    for b in builds:
        d = per_build[b]; t = stats["timing"][b]
        print(f"[{b}] coverage {d['coverage'][0]}/{d['coverage'][1]}  "
              f"recall@.5={d['recall@0.5']}  precision@.5={d['precision@0.5']}  "
              f"pred/img(med)={d['median_pred_per_img']}  count_err(med)={d['median_count_error']}")
        print(f"     distinct_labels={d['distinct_labels']}  labels={d['label_counts']}")
        print("     recall by tag: " + "  ".join(f"{tg}:{d['by_tag'][tg]['recall@0.5']}" for tg in TAGS_GENERAL))
        print(f"     wall med={t['wall_ms_med']}ms  encode med={t['image_encode_ms_med']}ms  total={t['total_wall_s']}s")
    if "determinism" in stats:
        dt = stats["determinism"]
        print(f"\ndeterminism {dt['pair']}: {dt['identical']} identical / {dt['differ']} differ")
    for k, v in stats["timing"].items():
        if "speedup" in k:
            print(f"{k}: {v}x")


# --------------------------------------------------------------------------- #
# Dogs mode: single-target "find the dog" coverage
# --------------------------------------------------------------------------- #
def analyze_dogs(out_dir, res, man, by):
    builds = sorted({r["build"] for r in res})
    cov = {b: defaultdict(lambda: [0, 0]) for b in builds}
    overall = {b: [0, 0] for b in builds}
    missed = {b: [] for b in builds}
    undercount = {b: [] for b in builds}   # multi-dog images where n_det < n_dog
    for fn, bd in by.items():
        tags = man[fn]["tags"]; n_dog = man[fn]["n_dog"]
        for b, r in bd.items():
            overall[b][1] += 1
            if r["n_det"] > 0:
                overall[b][0] += 1
            else:
                missed[b].append(fn)
            for t in tags:
                cov[b][t][1] += 1
                if r["n_det"] > 0:
                    cov[b][t][0] += 1
            if n_dog > 1 and r["n_det"] < n_dog:
                undercount[b].append((fn, r["n_det"], n_dog))

    stats = {
        "n_images": len(by),
        "builds": builds,
        "prompt": res[0]["prompt"],
        "coverage": {
            b: {"overall": overall[b],
                "by_tag": {t: cov[b][t] for t in TAGS_DOGS}}
            for b in builds},
        "missed_images": missed,
        "multi_dog_undercount": undercount,
        "determinism": determinism(by, builds),
        "timing": timing_block(res, builds),
    }

    json.dump(stats, open(out_dir / "stats.json", "w"), indent=1)

    print(f"images: {stats['n_images']}  prompt: {stats['prompt']!r}")
    for b in builds:
        o = overall[b]; t = stats["timing"][b]
        print(f"\n[{b}] coverage {o[0]}/{o[1]}  | " +
              "  ".join(f"{k}:{cov[b][k][0]}/{cov[b][k][1]}" for k in TAGS_DOGS))
        print(f"     wall med={t['wall_ms_med']}ms  encode med={t['image_encode_ms_med']}ms  "
              f"prefill={t['prefill_tok_s_med']}tok/s  gen={t['gen_tok_s_med']}tok/s  total={t['total_wall_s']}s")
    dt = stats["determinism"]
    if dt:
        print(f"\ndeterminism {dt['pair']}: {dt['identical']} identical / {dt['differ']} differ")
    for k, v in stats["timing"].items():
        if "speedup" in k:
            print(f"{k}: {v}x")
    print(f"missed ({builds[0]}): {missed[builds[0]]}")
    print(f"multi-dog undercount ({builds[0]}): {undercount[builds[0]]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", required=True, choices=["general", "dogs"])
    args = ap.parse_args()
    out_dir, res, man, by = load(args.mode)
    if args.mode == "general":
        analyze_general(out_dir, res, man, by)
    else:
        analyze_dogs(out_dir, res, man, by)


if __name__ == "__main__":
    main()
