"""Is the share of exposed-rebar annotations that violate the host rule a property of the labels, or of the raster
resolution and region definition? Uses the same 2,000 polygons (train + validation) at every setting:

  polygons at 1,024 px long side   (audit, build_audit.py)
  polygons at   640 px long side   (relation analysis)
  polygons at 512 x 512 px         (model input; images squashed to a square, as in the training cache)
  8-connected components >= 16 px of the union of all exposed-rebar polygons at 512 x 512 px, in the same images
                                   (region definition of the model evaluation)

A region violates the host rule if less than half of it lies inside spalling | cavity | rock pocket.

Usage:  python -I resolution_check.py   (reads ../../Voxel51_dacl10k/samples.json and all_exposed_rebar_regions.csv)
"""
import csv
import json
import sys
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
HOSTS = ("Spalling", "Cavity", "Rockpocket")
MIN_REGION_PX = 16


def raster(shapes, w, h):
    m = np.zeros((h, w), np.uint8)
    for shape in shapes:
        if len(shape) >= 3:
            pts = np.round((np.asarray(shape, np.float64) * [w, h] - 0.5) * 16).astype(np.int32)
            cv2.fillPoly(m, [pts], 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    regions = list(csv.DictReader(open(HERE / "all_exposed_rebar_regions.csv", encoding="utf-8")))
    want = {r["image"] for r in regions}
    with open(ROOT / "Voxel51_dacl10k" / "samples.json", encoding="utf-8") as f:
        samples = {s.get("name") or Path(s["filepath"]).stem: s for s in json.load(f)["samples"]}
    settings = {"polygons, 1024 px long side": 1024, "polygons, 640 px long side": 640, "polygons, 512 x 512 px": None}
    flags = {k: [] for k in settings}
    empty = {k: 0 for k in settings}
    comp_viol = comp_n = 0
    for image in sorted(want):
        s = samples[image]
        polylines = s["semseg_ground_truth_filled"]["polylines"]
        ers = [p for p in polylines if p["label"] == "ExposedRebars"]
        host_shapes = [sh for p in polylines if p["label"] in HOSTS for sh in p["points"]]
        ks = [int(r["region"]) for r in regions if r["image"] == image]
        W, H = s["metadata"]["width"], s["metadata"]["height"]
        for name, side in settings.items():
            w, h = (512, 512) if side is None else (max(1, round(W * side / max(W, H))), max(1, round(H * side / max(W, H))))
            host = raster(host_shapes, w, h)
            for k in ks:
                m = raster(ers[k]["points"], w, h)
                if not m.any():
                    empty[name] += 1
                    continue
                flags[name].append((image, k, bool((m & host).sum() * 2 < m.sum())))
            if side is None:  # the model-evaluation regions: components of the union of all exposed-rebar polygons
                er = raster([sh for p in ers for sh in p["points"]], w, h).astype(np.uint8)
                n, lab, stats, _ = cv2.connectedComponentsWithStats(er, connectivity=8)
                for i in range(1, n):
                    if stats[i, cv2.CC_STAT_AREA] >= MIN_REGION_PX:
                        comp = lab == i
                        comp_n += 1
                        comp_viol += bool((comp & host).sum() * 2 < comp.sum())

    ref = {(i, k): v for i, k, v in flags["polygons, 1024 px long side"]}
    res = {}
    for name, rows in flags.items():
        same = [v == ref[(i, k)] for i, k, v in rows if (i, k) in ref]
        res[name] = {"regions": len(rows), "empty": empty[name], "violating_pct": 100 * np.mean([v for *_, v in rows]),
                     "same_flag_as_1024_pct": 100 * np.mean(same)}
        print(f"{name:<34} {len(rows):>5} polygons ({empty[name]} vanish), host rule violated by "
              f"{res[name]['violating_pct']:.1f}%, same flag as at 1,024 px for {res[name]['same_flag_as_1024_pct']:.1f}%")
    res["components, 512 x 512 px"] = {"regions": comp_n, "violating_pct": 100 * comp_viol / comp_n}
    print(f"{'components >= 16 px, 512 x 512 px':<34} {comp_n:>5} regions, host rule violated by {100 * comp_viol / comp_n:.1f}%")
    (HERE / "resolution_check.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
