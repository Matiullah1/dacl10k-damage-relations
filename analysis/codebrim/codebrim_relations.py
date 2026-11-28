"""Corrosion- and moisture-chain relations in CODEBRIM bounding-box annotations (Mundt et al., CVPR 2019):
share of class-A boxes that lie inside / near class B, compared with a label-permutation null model.

CODEBRIM boxes are multi-label: a box labelled both ExposedBars and Spallation counts as "inside" by itself. A
shuffled-layout null (moving boxes between images) cannot reproduce such same-box co-labelling and would inflate the
lift, so the null here randomly reassigns the B label among all boxes (same number of B boxes, same geometry) and
recomputes the rule; the lift is observed / mean null over DRAWS permutations.

Usage:  python -I codebrim_relations.py --ann "..\\..\\external\\codebrim\\original_dataset\\annotations"
"""
import argparse
import random
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

CLASSES = ["Crack", "Spallation", "Efflorescence", "ExposedBars", "CorrosionStain"]
GRID = 512        # coverage computed on a grid with this long side
NEAR = 0.05       # "near": within 5% of the image's long side
DRAWS = 30
RULES = [  # (A, [B...], kind, label)
    ("ExposedBars", ["Spallation"], "inside", "Exposed bars inside spallation"),
    ("ExposedBars", ["CorrosionStain"], "inside", "Exposed bars inside corrosion stain"),
    ("ExposedBars", ["CorrosionStain"], "near", "Exposed bars near corrosion stain"),
    ("Spallation", ["ExposedBars"], "near", "Spallation near exposed bars"),
    ("CorrosionStain", ["ExposedBars"], "near", "Corrosion stain near exposed bars"),
    ("Efflorescence", ["Crack"], "near", "Efflorescence near cracks"),
    ("Efflorescence", ["Crack"], "inside", "Efflorescence inside cracks (same box)"),
]


def parse(ann_dir):
    imgs = []
    for f in sorted(Path(ann_dir).glob("*.xml")):
        root = ET.parse(f).getroot()
        W, H = int(root.find("size/width").text), int(root.find("size/height").text)
        boxes = []
        for o in root.findall("object"):
            bb = o.find("bndbox")
            box = [float(bb.find(k).text) for k in ("xmin", "ymin", "xmax", "ymax")]
            labels = {c for c in CLASSES if o.find(f"Defect/{c}") is not None and o.find(f"Defect/{c}").text.strip() == "1"}
            if labels and box[2] > box[0] and box[3] > box[1]:
                boxes.append((np.array(box) / [W, H, W, H], labels))
        if boxes:
            imgs.append({"name": f.stem, "W": W, "H": H, "boxes": boxes})
    return imgs


def grid_shape(img):
    s = GRID / max(img["W"], img["H"])
    return max(1, round(img["H"] * s)), max(1, round(img["W"] * s))


def mask_of(boxes, shape):
    m = np.zeros(shape, bool)
    h, w = shape
    for b in boxes:
        x0, y0, x1, y1 = int(b[0] * w), int(b[1] * h), int(np.ceil(b[2] * w)), int(np.ceil(b[3] * h))
        m[max(0, y0):min(h, y1), max(0, x0):min(w, x1)] = True
    return m


def rect_dist(a, b, W, H):
    """Euclidean distance between two normalised boxes, in pixels of the original image."""
    dx = max(b[0] - a[2], a[0] - b[2], 0) * W
    dy = max(b[1] - a[3], a[1] - b[3], 0) * H
    return float(np.hypot(dx, dy))


def satisfied(abox, own_labels, bboxes, kind, Bs, img, shape):
    if own_labels & set(Bs):
        return True
    if not bboxes:
        return False
    if kind == "near":
        return min(rect_dist(abox, b, img["W"], img["H"]) for b in bboxes) <= NEAR * max(img["W"], img["H"])
    a_mask = mask_of([abox], shape)
    return (a_mask & mask_of(bboxes, shape)).sum() * 2 >= a_mask.sum()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ann", required=True)
    ap.add_argument("--tables-out", default=str(Path(__file__).resolve().parents[2] / "paper" / "tables"))
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    rng = random.Random(a.seed)
    imgs = parse(a.ann)
    nbox = sum(len(i["boxes"]) for i in imgs)
    print(f"{len(imgs)} annotated images, {nbox} defect boxes")
    for c in CLASSES:
        print(f"  {c:<15} {sum(c in l for i in imgs for _, l in i['boxes']):>5} boxes in {sum(any(c in l for _, l in i['boxes']) for i in imgs):>4} images")

    shapes = [grid_shape(im) for im in imgs]
    flat = [(j, k) for j, im in enumerate(imgs) for k in range(len(im["boxes"]))]

    def hold_rate(A, Bs, kind, is_b):
        """Share of A boxes satisfying the rule, given B membership is_b[(image, box)]."""
        n = hold = 0
        for j, im in enumerate(imgs):
            for idx, (abox, labels) in enumerate(im["boxes"]):
                if A not in labels:
                    continue
                own = set(Bs) if is_b[(j, idx)] else set()
                others = [b for k, (b, _) in enumerate(im["boxes"]) if k != idx and is_b[(j, k)]]
                n += 1
                hold += satisfied(abox, own, others, kind, Bs, im, shapes[j])
        return n, 100 * hold / n

    rows = []
    print(f"\nrule                                         A boxes  holds%  null% (label permutation, {DRAWS} draws)  lift")
    for A, Bs, kind, label in RULES:
        real = {(j, k): bool(set(Bs) & imgs[j]["boxes"][k][1]) for j, k in flat}
        n, obs = hold_rate(A, Bs, kind, real)
        nulls = []
        for _ in range(DRAWS):
            flags = list(real.values())
            rng.shuffle(flags)
            nulls.append(hold_rate(A, Bs, kind, dict(zip(real.keys(), flags)))[1])
        null = float(np.mean(nulls))
        rows.append((label, kind, n, obs, null, obs / null if null else float("inf"), float(np.std(nulls))))
        print(f"{label:<44} {n:>7} {obs:>7.1f} {null:>7.1f} (sd {rows[-1][6]:.1f})                    {rows[-1][5]:>6.2f}")

    print("\nco-labelling within the same box: P(B | box has A) vs P(B) over all boxes")
    labels_all = [l for i in imgs for _, l in i["boxes"]]
    for A_, B_ in (("ExposedBars", "Spallation"), ("ExposedBars", "CorrosionStain"), ("Efflorescence", "Crack"),
                   ("CorrosionStain", "ExposedBars"), ("Spallation", "ExposedBars")):
        a_boxes = [l for l in labels_all if A_ in l]
        pba = sum(B_ in l for l in a_boxes) / len(a_boxes)
        pb = sum(B_ in l for l in labels_all) / len(labels_all)
        print(f"  P({B_} | {A_}) = {100 * pba:.1f}%   P({B_}) = {100 * pb:.1f}%   lift {pba / pb:.2f}")

    lines = [f"{lab} & {kind} & {n:,} & {o:.1f} & {nu:.1f} & {li:.2f} \\\\" for lab, kind, n, o, nu, li, _ in rows]
    Path(a.tables_out, "tab_codebrim.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {Path(a.tables_out, 'tab_codebrim.tex')}")


if __name__ == "__main__":
    main()
