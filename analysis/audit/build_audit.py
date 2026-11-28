"""Annotation audit for dacl10k: finds ExposedRebars regions that break the corrosion rules and builds a
blind review page (crops + verdict buttons) for checking them by hand.

Rules checked per ExposedRebars polygon (train + validation labels):
  * no_host : less than 50% of the region lies inside Spalling | Cavity | Rockpocket
  * no_rust : no Rust within 5% of the image's long side

Review set = every flagged region + a random control sample of rule-following regions, shuffled together
(fixed seed). The page shows only crops and ids, so the reviewer doesn't know which group a region is in;
audit_key.csv holds the flags. Reviewing the first N items gives an unbiased sample of the whole set.

Usage:  python -I build_audit.py --dataset "..\\..\\Voxel51_dacl10k" --out .
"""
import argparse
import csv
import json
import os
import random

import cv2
import numpy as np

HOSTS = ("Spalling", "Cavity", "Rockpocket")
NEEDED = HOSTS + ("Rust", "Hollowareas", "ExposedRebars")
WORK = 1024             # metrics are computed on a grid with this long side
RUST_RADIUS_PCT = 5.0   # "Rust within 5% of the image's long side"
# BGR outline colours for the crops
COLOURS = {"Spalling": (255, 120, 30), "Cavity": (60, 200, 60), "Rockpocket": (220, 60, 220),
           "Rust": (0, 150, 255), "Hollowareas": (0, 230, 255), "ExposedRebars": (40, 40, 255)}


def raster(shapes, w, h):
    m = np.zeros((h, w), np.uint8)
    for shape in shapes:
        if len(shape) >= 3:
            pts = np.round((np.asarray(shape, np.float64) * [w, h] - 0.5) * 16).astype(np.int32)
            cv2.fillPoly(m, [pts], 1, lineType=cv2.LINE_8, shift=4)
    return m.astype(bool)


def name_of(s):
    return s.get("name") or os.path.splitext(os.path.basename(s["filepath"]))[0]


def split_of(s):
    tags = s.get("tags") or []
    return "train" if "train" in tags else "validation" if "validation" in tags else None


def measure(samples):
    """One row per ExposedRebars polygon with containment / distance metrics and rule flags."""
    rows, skipped = [], 0
    for s in samples:
        split = split_of(s)
        polylines = (s.get("semseg_ground_truth_filled") or {}).get("polylines") or []
        ers = [p for p in polylines if p["label"] == "ExposedRebars"]
        if not split or not ers:
            continue
        W, H = s["metadata"]["width"], s["metadata"]["height"]
        sc = WORK / max(W, H)
        w, h = max(1, round(W * sc)), max(1, round(H * sc))
        shapes = {c: [sh for p in polylines if p["label"] == c for sh in p["points"]] for c in NEEDED}
        masks = {c: raster(shapes[c], w, h) for c in HOSTS + ("Rust", "Hollowareas")}
        host = masks["Spalling"] | masks["Cavity"] | masks["Rockpocket"]
        rust = masks["Rust"]
        dist = cv2.distanceTransform((~rust).astype(np.uint8), cv2.DIST_L2, 5) if rust.any() else None
        for k, p in enumerate(ers):
            m = raster(p["points"], w, h)
            area = int(m.sum())
            if area == 0:
                skipped += 1
                continue
            pts = np.concatenate([np.asarray(sh, np.float64) for sh in p["points"] if len(sh)])
            frac = lambda mask: float((m & mask).sum() / area)
            rust_pct = None if dist is None else float(dist[m].min()) / max(w, h) * 100
            row = {
                "image": name_of(s), "split": split, "file": s["filepath"], "region": k,
                "area_px_at_1024": area, "width": W, "height": H,
                "inside_host": round(frac(host), 3),
                "inside_spalling": round(frac(masks["Spalling"]), 3),
                "inside_cavity": round(frac(masks["Cavity"]), 3),
                "inside_rockpocket": round(frac(masks["Rockpocket"]), 3),
                "inside_rust": round(frac(rust), 3),
                "inside_hollowareas": round(frac(masks["Hollowareas"]), 3),
                "rust_distance_pct": "" if rust_pct is None else round(rust_pct, 2),
                "x0": pts[:, 0].min(), "y0": pts[:, 1].min(), "x1": pts[:, 0].max(), "y1": pts[:, 1].max(),
            }
            row["flag_no_host"] = row["inside_host"] < 0.5
            row["flag_no_rust"] = rust_pct is None or rust_pct > RUST_RADIUS_PCT
            row["flagged"] = row["flag_no_host"] or row["flag_no_rust"]
            rows.append(row)
    return rows, skipped


def render_crop(img, polylines, row, out_path, panel=420):
    """Raw crop | crop with label outlines (target region filled red), side by side."""
    H, W = img.shape[:2]
    x0, y0, x1, y1 = row["x0"] * W, row["y0"] * H, row["x1"] * W, row["y1"] * H
    margin = max(0.75 * max(x1 - x0, y1 - y0), 0.05 * max(W, H))
    cx0, cy0 = int(max(0, x0 - margin)), int(max(0, y0 - margin))
    cx1, cy1 = int(min(W, x1 + margin)), int(min(H, y1 + margin))
    thick = max(2, round(max(cx1 - cx0, cy1 - cy0) / 250))

    over = img.copy()
    target = [p for p in polylines if p["label"] == "ExposedRebars"][row["region"]]
    fill = over.copy()
    for sh in target["points"]:
        if len(sh) >= 3:
            cv2.fillPoly(fill, [np.round(np.asarray(sh) * [W, H]).astype(np.int32)], COLOURS["ExposedRebars"])
    over = cv2.addWeighted(fill, 0.35, over, 0.65, 0)
    for p in polylines:
        if p["label"] in COLOURS:
            t = thick * 2 if p is target else thick
            for sh in p["points"]:
                if len(sh) >= 2:
                    cv2.polylines(over, [np.round(np.asarray(sh) * [W, H]).astype(np.int32)], True, COLOURS[p["label"]], t)

    raw, ann = img[cy0:cy1, cx0:cx1], over[cy0:cy1, cx0:cx1]
    s = panel / max(raw.shape[:2])
    size = (max(1, round(raw.shape[1] * s)), max(1, round(raw.shape[0] * s)))
    raw, ann = cv2.resize(raw, size, interpolation=cv2.INTER_AREA), cv2.resize(ann, size, interpolation=cv2.INTER_AREA)
    gap = np.full((size[1], 8, 3), 255, np.uint8)
    cv2.imwrite(out_path, np.hstack([raw, gap, ann]), [cv2.IMWRITE_JPEG_QUALITY, 85])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default=".")
    ap.add_argument("--controls", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()

    with open(os.path.join(a.dataset, "samples.json"), encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    by_name = {name_of(s): s for s in samples}
    rows, skipped = measure(samples)

    rng = random.Random(a.seed)
    flagged = [r for r in rows if r["flagged"]]
    compliant = [r for r in rows if not r["flagged"]]
    controls = rng.sample(compliant, min(a.controls, len(compliant)))
    review = flagged + controls
    rng.shuffle(review)
    for i, r in enumerate(review, 1):
        r["review_id"] = f"R{i:03d}"
        r["group"] = "flagged" if r["flagged"] else "control"

    os.makedirs(os.path.join(a.out, "crops"), exist_ok=True)
    review.sort(key=lambda r: r["image"])  # load each photo once
    for name in sorted({r["image"] for r in review}):
        s = by_name[name]
        img = cv2.imread(os.path.join(a.dataset, s["filepath"]), cv2.IMREAD_COLOR)
        polylines = s["semseg_ground_truth_filled"]["polylines"]
        for r in (r for r in review if r["image"] == name):
            render_crop(img, polylines, r, os.path.join(a.out, "crops", f"{r['review_id']}.jpg"))
    review.sort(key=lambda r: r["review_id"])

    cols = ["review_id", "group", "image", "split", "region", "flag_no_host", "flag_no_rust", "inside_host",
            "inside_spalling", "inside_cavity", "inside_rockpocket", "inside_rust", "inside_hollowareas",
            "rust_distance_pct", "area_px_at_1024", "width", "height", "file"]
    with open(os.path.join(a.out, "audit_key.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(review)
    all_cols = [c for c in cols if c not in ("review_id", "group")] + ["flagged"]
    with open(os.path.join(a.out, "all_exposed_rebar_regions.csv"), "w", newline="", encoding="utf-8") as f:
        wr = csv.DictWriter(f, fieldnames=all_cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)

    template = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "review_template.html"), encoding="utf-8").read()
    items = [{"id": r["review_id"], "src": f"crops/{r['review_id']}.jpg"} for r in review]
    with open(os.path.join(a.out, "review.html"), "w", encoding="utf-8") as f:
        f.write(template.replace("__ITEMS__", json.dumps(items)))

    n = lambda cond: sum(1 for r in rows if cond(r))
    print(f"ExposedRebars regions: {len(rows)} (train {n(lambda r: r['split'] == 'train')}, "
          f"validation {n(lambda r: r['split'] == 'validation')}); skipped {skipped} thinner than a pixel at {WORK}px")
    print(f"flagged: {len(flagged)}  (no host: {n(lambda r: r['flag_no_host'])}, no rust nearby: {n(lambda r: r['flag_no_rust'])}, "
          f"both: {n(lambda r: r['flag_no_host'] and r['flag_no_rust'])})")
    print(f"  of the no-host regions, mostly inside Hollowareas: {n(lambda r: r['flag_no_host'] and r['inside_hollowareas'] >= 0.5)}")
    print(f"review set: {len(review)} = {len(flagged)} flagged + {len(controls)} controls, {len({r['image'] for r in review})} photos")


if __name__ == "__main__":
    main()
