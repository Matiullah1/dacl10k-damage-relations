"""Same-scene sensitivity check: are the validation and screening results affected by photographs of the same scene that
fall into different splits?

A visually verified near-duplicate search (analysis/near_duplicates/verified_pairs.csv; pairs judged
"same_photo" or "same_scene") found (a) validation images with a photograph of the same scene in the training split and
(b) training images outside the 10% subset with a photograph of the same scene inside it. This script removes
  - the validation images of (a) from the prediction results of the five baseline runs (rule violations, detection of
    annotated regions, false-positive shares, Table 9 review orders and AUROCs), and
  - the exposed-reinforcement polygons in the images of (b) from the annotation screening (Table 12 orders; weights,
    budgets and the combined score recomputed on the reduced population),
and reports each statistic with and without them (point estimates; same definitions as screening.py and
host_comparator.py). Pixel-level IoU is not recomputed (it needs the checkpoints).
Usage:  python -I same_scene_sensitivity.py      (writes same_scene_sensitivity.json)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(HERE))
import host_comparator as hc  # noqa: E402
from screening import BASELINES, BUDGETS, METHODS, TARGETS, fp_recall, inclusion, load_predictions  # noqa: E402

PAIRS = ROOT / "analysis" / "near_duplicates" / "verified_pairs.csv"  # visually verified near-duplicate pairs


def same_scene_sets():
    pairs = [p for p in csv.DictReader(open(PAIRS, encoding="utf-8")) if p["verdict"] in ("same_photo", "same_scene")]
    val = {p[s] for p in pairs if p["category"].startswith("a:") for s in ("stem_i", "stem_j") if "validation" in p[s]}
    outside = {p[s] for p in pairs if p["category"].startswith("b:")
               for s, g in (("stem_i", "g_i"), ("stem_j", "g_j")) if p[g] == "train_other"}
    return val, outside


def prediction_stats(d, labels):
    """d: predicted regions of the five baselines (screening_regions.csv); labels: annotated regions per run."""
    out = {}
    v, fo = d[d["viol"]], d[~d["viol"]]
    out["FP share, rule-violating predictions"] = 100 * v["fp"].mean()
    out["FP share, rule-following predictions"] = 100 * fo["fp"].mean()
    out["FP share difference (points)"] = out["FP share, rule-violating predictions"] - out["FP share, rule-following predictions"]
    for run, r in d.groupby("run"):
        out[f"model host violations (%), {run}"] = 100 * r["viol"].mean()
    for run, lab in labels.items():
        fol, vio = lab[lab["inside_host"].astype(bool)], lab[~lab["inside_host"].astype(bool)]
        out[f"found, rule-following labels (%), {run}"] = 100 * fol["detected"].astype(bool).mean()
        out[f"found, rule-violating labels (%), {run}"] = 100 * vio["detected"].astype(bool).mean()
    lab0 = next(iter(labels.values()))
    out["annotation host violations (%)"] = 100 * (~lab0["inside_host"].astype(bool)).mean()
    for m in ("Low confidence", "Rule (violating first)", "Rule, then low confidence"):
        for b in (0.10, 0.20, 0.30):
            out[f"Table 9: {m} @ {int(100 * b)}%"] = fp_recall(d, m, b)
        out[f"Table 9: {m} AUROC"] = float(roc_auc_score(d["fp"], METHODS[m](d)))
    return out


def screening_points(a):
    """Point estimates of the share of errors found, exactly as host_comparator.analyse (without the bootstrap)."""
    a = a.copy()
    a["combined"] = (rankdata(-a["p"]) + rankdata(a["hostgap_in"])) / (2 * len(a))
    groups = {"flagged": a["flagged"].to_numpy(), "not": ~a["flagged"].to_numpy()}
    dec = a["decided"].to_numpy()
    w = np.zeros(len(a))
    for g, m in groups.items():
        w[dec & m] = m.sum() / (dec & m).sum()
    od = hc.orders(a)
    out = {}
    for m in ("Rule (flagged first)", "Low model probability", "Host gap (model)", "Model combined", "Rule, then model combined"):
        for target in TARGETS:
            e = a[target].to_numpy(float)
            for b in (0.10, 0.20):
                inc = inclusion(od[m], int(round(b * len(a))))
                out[f"Table 12: {m}, {target} @ {int(100 * b)}%"] = float(100 * (inc * w * e).sum() / (w * e).sum())
    return out


def compare(full, reduced):
    rows = {k: {"all": full[k], "excluded": reduced[k], "change": reduced[k] - full[k]} for k in full}
    return rows, max(abs(r["change"]) for k, r in rows.items() if "AUROC" not in k), max(
        (abs(r["change"]) for k, r in rows.items() if "AUROC" in k), default=0.0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    val, outside = same_scene_sets()
    res = {"validation_images_excluded": sorted(val), "training_images_excluded_from_screening": sorted(outside)}

    # predictions on the validation split (five baselines)
    d = load_predictions(ROOT / "runs", list(BASELINES))
    labels = {run: pd.read_csv(ROOT / "runs" / run / "er_blobs_labels.csv") for run in BASELINES}
    keep = ~d["image"].isin(val)
    labels_red = {run: lab[~lab["image"].isin(val)] for run, lab in labels.items()}
    res["predictions"] = {"regions_removed": int((~keep).sum()),
                          "annotated_regions_removed": int(len(next(iter(labels.values()))) - len(next(iter(labels_red.values()))))}
    rows, max_pct, max_auc = compare(prediction_stats(d, labels), prediction_stats(d[keep].reset_index(drop=True), labels_red))
    res["predictions"].update({"stats": rows, "max_abs_change_points": max_pct, "max_abs_change_auroc": max_auc})
    print(f"validation images excluded: {len(val)}; predicted regions removed: {res['predictions']['regions_removed']} "
          f"(five runs); annotated regions removed: {res['predictions']['annotated_regions_removed']}")
    print(f"  largest change: {max_pct:.2f} percentage points; AUROC {max_auc:.3f}")

    # annotation screening (1,868 eligible polygons)
    res["screening"] = {}
    for n in (1, 2):
        a = hc.load(HERE / "annotation_host.csv", f"round2/verdicts_reviewer{n}.csv")
        drop = a["image"].isin(outside)
        red = a[~drop].reset_index(drop=True)
        rows, max_pct, _ = compare(screening_points(a), screening_points(red))
        res["screening"][f"reviewer{n}"] = {"polygons_removed": int(drop.sum()), "audited_removed": int(a[drop]["verdict"].notna().sum()),
                                            "polygons_left": len(red), "stats": rows, "max_abs_change_points": max_pct}
        print(f"reviewer {n}: screened polygons removed {int(drop.sum())} (audited {res['screening'][f'reviewer{n}']['audited_removed']}); "
              f"largest change in Table 12 estimates: {max_pct:.2f} points")
    (HERE / "same_scene_sensitivity.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"wrote {HERE / 'same_scene_sensitivity.json'}")


if __name__ == "__main__":
    main()
