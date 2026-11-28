"""Reference sheet for the audit: real annotated examples of Cavity, Rockpocket, Spalling and Hollowareas.
Examples come only from training images WITHOUT ExposedRebars, so none of them appear in the audit.

Usage:  python -I class_reference.py --dataset "..\\..\\Voxel51_dacl10k" --out class_reference.jpg
"""
import argparse
import json
import os
import random

import cv2
import numpy as np

CLASSES = {"Cavity": (60, 200, 60), "Rockpocket": (220, 60, 220), "Spalling": (255, 120, 30), "Hollowareas": (0, 230, 255)}
PER_CLASS, TILE = 4, 300


def crop_for(img, shapes, colour):
    H, W = img.shape[:2]
    pts = np.concatenate([np.asarray(s, np.float64) for s in shapes]) * [W, H]
    x0, y0 = pts.min(0)
    x1, y1 = pts.max(0)
    side = max(x1 - x0, y1 - y0) * 1.8 + 0.04 * max(W, H)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    a, b = int(max(0, cx - side / 2)), int(max(0, cy - side / 2))
    c, d = int(min(W, cx + side / 2)), int(min(H, cy + side / 2))
    over = img.copy()
    thick = max(2, round((c - a) / 150))
    for s in shapes:
        cv2.polylines(over, [np.round(np.asarray(s) * [W, H]).astype(np.int32)], True, colour, thick)
    raw, ann = img[b:d, a:c], over[b:d, a:c]
    sz = (TILE, max(1, round(TILE * raw.shape[0] / raw.shape[1])))
    tile = np.full((TILE, 2 * TILE + 6, 3), 255, np.uint8)
    for k, part in enumerate((raw, ann)):
        p = cv2.resize(part, sz, interpolation=cv2.INTER_AREA)[:TILE]
        tile[: p.shape[0], k * (TILE + 6): k * (TILE + 6) + TILE] = p
    return tile


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--out", default="class_reference.jpg")
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()
    with open(os.path.join(a.dataset, "samples.json"), encoding="utf-8") as f:
        samples = json.load(f)["samples"]
    pool = [s for s in samples if "train" in (s.get("tags") or [])]
    pool = [s for s in pool if not any(p["label"] == "ExposedRebars"
                                       for p in (s.get("semseg_ground_truth_filled") or {}).get("polylines") or [])]
    rng = random.Random(a.seed)
    rows = []
    for cls, colour in CLASSES.items():
        cands = [(s, p) for s in pool for p in s["semseg_ground_truth_filled"]["polylines"] if p["label"] == cls]
        rng.shuffle(cands)
        tiles, used = [], set()
        for s, p in cands:
            if s["filepath"] in used:
                continue
            img = cv2.imread(os.path.join(a.dataset, s["filepath"]))
            if img is None:
                continue
            tiles.append(crop_for(img, [sh for sh in p["points"] if len(sh) >= 3], colour))
            used.add(s["filepath"])
            if len(tiles) == PER_CLASS:
                break
        label = np.full((40, tiles[0].shape[1] * 2 + 10, 3), 255, np.uint8)
        cv2.putText(label, f"{cls}  (left: photo, right: label outline)", (6, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 2)
        grid = [np.hstack([tiles[i], np.full((TILE, 10, 3), 255, np.uint8), tiles[i + 1]]) for i in range(0, PER_CLASS, 2)]
        rows += [label] + grid + [np.full((14, label.shape[1], 3), 255, np.uint8)]
    cv2.imwrite(a.out, np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print("written", a.out)


if __name__ == "__main__":
    main()
