"""Contact sheet of candidate examples for the paper's figure of real inspection images (annotation audit).

Cases, each from regions on which both reviewers gave the same verdict (and, where relevant, the same note type):
  (a) correct and rule-following: exposed rebar at least half inside spalling and inside rust (control group)
  (b) correct exception: thin cover (rule-violating, both "Labels correct" with note "thin cover")
  (c) missing spalling (both "A label is missing", note spalling, not "labelled as")
  (d) spalling or rock pocket annotated as erosion ("labelled as erosion")
  (e) rust stain marked as exposed rebar (both "Label is wrong", note rust stain)
  (f) steel element or nail marked as exposed rebar (both "Label is wrong", note nail / plate / pipe / angle ...)
Up to five candidates per case, each from a different photo where possible, preferring regions large enough to be
visible in print. Each tile is a crop around the region from the original photo, drawn like the review page: the
region under review lightly filled red, other labels as outlines (spalling blue, cavity green, rock pocket magenta,
rust orange dotted, hollow area yellow dashed, erosion cyan dash-dot, other exposed rebar red dashed).

Writes round2/figure_candidates.png and round2/figure_candidates.csv (card id, review id, image, notes).

Usage:  python -I figure_candidates.py
"""
import csv
import json
import random
import re
import sys
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
R2 = HERE / "round2"
PER_CASE = 5
SEED = 7
STYLE = {"Spalling": ("#1e78ff", "-"), "Cavity": ("#3cc83c", "-"), "Rockpocket": ("#dc3cdc", "-"),
         "Rust": ("#ff9600", (0, (1, 1.5))), "Hollowareas": ("#ffe600", (0, (5, 3))), "WConccor": ("#00d2d2", "-."),
         "ExposedRebars": ("#ff2828", (0, (4, 2)))}
CASES = [
    ("a", "(a) Correct: inside\nspalling and rust",
     lambda k, v1, v2: k["group"] == "control" and v1["verdict"] == v2["verdict"] == "ok"
     and float(k["inside_spalling"]) >= 0.5 and float(k["inside_rust"]) >= 0.5),
    ("b", "(b) Correct exception:\nthin cover",
     lambda k, v1, v2: v1["verdict"] == v2["verdict"] == "ok" and all("thin cover" in v["note"].lower() for v in (v1, v2))),
    ("c", "(c) Label missing:\nspalling",
     lambda k, v1, v2: v1["verdict"] == v2["verdict"] == "missing"
     and all("spall" in v["note"].lower() and "labelled as" not in v["note"].lower() for v in (v1, v2))),
    ("d", "(d) Spalling or rock\npocket labelled\nas erosion",
     lambda k, v1, v2: v1["verdict"] == v2["verdict"] == "missing" and all("labelled as erosion" in v["note"].lower() for v in (v1, v2))),
    ("e", "(e) Label wrong:\nrust stain",
     lambda k, v1, v2: v1["verdict"] == v2["verdict"] == "wrong" and all(re.search(r"stain|rust", v["note"].lower()) for v in (v1, v2))),
    ("f", "(f) Label wrong: steel\nelement or nail",
     lambda k, v1, v2: v1["verdict"] == v2["verdict"] == "wrong"
     and all(re.search(r"nail|tie|wire|plate|pipe|angle|steel|fixer|bolt|joint", v["note"].lower()) for v in (v1, v2))),
]


def load(path, keycol):
    return {r[keycol]: r for r in csv.DictReader(open(path, newline="", encoding="utf-8-sig"))}


def draw_tile(ax, sample, region, title):
    W, H = sample["metadata"]["width"], sample["metadata"]["height"]
    img = cv2.cvtColor(cv2.imread(str(ROOT / "Voxel51_dacl10k" / sample["filepath"])), cv2.COLOR_BGR2RGB)
    h, w = img.shape[:2]
    polylines = sample["semseg_ground_truth_filled"]["polylines"]
    ers = [p for p in polylines if p["label"] == "ExposedRebars"]
    target = ers[region]
    pts = [pt for sh in target["points"] for pt in sh]
    x0, x1 = min(p[0] for p in pts) * w, max(p[0] for p in pts) * w
    y0, y1 = min(p[1] for p in pts) * h, max(p[1] for p in pts) * h
    side = max(x1 - x0, y1 - y0) * 3, 0.18 * max(w, h)
    side = max(side)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    left, top = max(0, cx - side / 2), max(0, cy - side / 2)
    right, bottom = min(w, left + side), min(h, top + side)
    left, top = max(0, right - side), max(0, bottom - side)
    ax.imshow(img)
    for sh in target["points"]:
        if len(sh) >= 3:
            ax.add_patch(Polygon([(x * w, y * h) for x, y in sh], closed=True, facecolor=(1, 0.16, 0.16, 0.28),
                                 edgecolor="#ff2828", linewidth=1.6))
    for p in polylines:
        if p["label"] not in STYLE or p is target:
            continue
        col, ls = STYLE[p["label"]]
        for sh in p["points"]:
            if len(sh) >= 3:
                ax.add_patch(Polygon([(x * w, y * h) for x, y in sh], closed=True, fill=False, edgecolor=col,
                                     linestyle=ls, linewidth=1.4))
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title, fontsize=7, pad=2)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    key2 = load(R2 / "audit2_key.csv", "card_id")
    key1 = load(HERE / "audit_key.csv", "review_id")
    v1 = load(R2 / "package" / "audit2_verdicts_reviewer1.csv", "card_id")
    v2 = load(R2 / "package" / "audit2_verdicts_reviewer2.csv", "card_id")
    rng = random.Random(SEED)
    chosen, used_photos = {}, set()
    for code, title, cond in CASES:
        pool = [c for c in sorted(key2) if cond(key1[key2[c]["review_id"]], v1[c], v2[c])]
        big = [c for c in pool if int(key1[key2[c]["review_id"]]["area_px_at_1024"]) >= 1500]
        rng.shuffle(big)
        rest = [c for c in pool if c not in big]
        rng.shuffle(rest)
        picks = []
        for c in big + rest:
            photo = key2[c]["image"]
            if photo in used_photos or any(key2[x]["image"] == photo for x in picks):
                continue
            picks.append(c)
            if len(picks) == PER_CASE:
                break
        used_photos.update(key2[c]["image"] for c in picks)
        chosen[code] = (title, picks, len(pool))
        print(f"{title.replace(chr(10), ' ')}: {len(pool)} agreed regions, {len(picks)} candidates: {', '.join(picks)}")

    samples_needed = {key2[c]["image"] for _, picks, _ in chosen.values() for c in picks}
    samples = {}
    for s in json.load(open(ROOT / "Voxel51_dacl10k" / "samples.json", encoding="utf-8"))["samples"]:
        name = s.get("name") or Path(s["filepath"]).stem
        if name in samples_needed:
            samples[name] = s

    fig, axes = plt.subplots(len(CASES), PER_CASE, figsize=(PER_CASE * 2.3, len(CASES) * 2.55))
    rows = []
    for r, (code, _, _) in enumerate(CASES):
        title, picks, n = chosen[code]
        axes[r, 0].annotate(f"{title}\n({n} agreed regions)", xy=(0, 0.5), xycoords="axes fraction", xytext=(-8, 0),
                            textcoords="offset points", ha="right", va="center", fontsize=8, fontweight="bold")
        for col in range(PER_CASE):
            ax = axes[r, col]
            if col >= len(picks):
                ax.axis("off")
                continue
            c = picks[col]
            note = v1[c]["note"] or "no note"
            draw_tile(ax, samples[key2[c]["image"]], int(key2[c]["region"]), f"{c}\n{note[:40]}")
            rows.append({"case": code, "card_id": c, "review_id": key2[c]["review_id"], "image": key2[c]["image"],
                         "region": key2[c]["region"], "group": key2[c]["group"], "note_reviewer1": v1[c]["note"],
                         "note_reviewer2": v2[c]["note"]})
    fig.subplots_adjust(left=0.15, right=0.995, top=0.98, bottom=0.01, wspace=0.05, hspace=0.28)
    fig.savefig(R2 / "figure_candidates.png", dpi=170)
    with open(R2 / "figure_candidates.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {R2 / 'figure_candidates.png'} and figure_candidates.csv ({len(rows)} candidates)")


if __name__ == "__main__":
    main()
