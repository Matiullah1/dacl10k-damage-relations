"""Sensitivity check for Table 9: false-positive recovery counted within each held-out fold.

The logistic review orders use out-of-fold probabilities from five separately fitted models. Ranking regions from
different folds together (as in screening.py) mixes scores that are not on a common scale. Here each run's regions are
ranked separately within every held-out fold, the review budget is applied per run and fold, and the recovered false
positives are summed over runs and folds. Intervals: bootstrap over images (fold membership kept with each image), the
out-of-fold scores held fixed, as in screening.py.

Usage:  python -I within_fold_recovery.py [--boot N]   (writes within_fold_recovery.json)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold

sys.path.insert(0, str(Path(__file__).resolve().parent))
import screening as S  # noqa: E402

HERE = Path(__file__).resolve().parent
METHODS = ["Random", "Low confidence", "Small area", "Rule (violating first)", "Rule, then low confidence",
           "Learned, without rule", "Learned, with rule flag", "Learned, with rule"]
BUDGETS = (0.10, 0.20, 0.30, "rule")
DIFFS = [("Learned, with rule flag", "Learned, without rule"), ("Learned, with rule", "Learned, without rule"),
         ("Rule, then low confidence", "Low confidence"), ("Rule (violating first)", "Low confidence"),
         ("Learned, with rule flag", "Low confidence")]


def prepare():
    d = S.add_learned(S.load_predictions(S.ROOT / "runs", list(S.BASELINES)), {})
    d["fold"] = -1
    for i, (_, te) in enumerate(GroupKFold(5).split(d, groups=d["image"])):   # same folds as screening.py
        d.loc[d.index[te], "fold"] = i
    d["cell"] = d["run"].astype(str) + "|" + d["fold"].astype(str)
    scores = {m: S.METHODS[m](d) for m in METHODS}
    return d, scores


def recall_table(cell, fp, scores, budgets):
    """Pooled share (%) of false positives found when each run-fold cell is reviewed up to the budget."""
    out = {}
    cells = {}
    for i, c in enumerate(cell):
        cells.setdefault(c, []).append(i)
    cells = [np.array(v) for v in cells.values()]
    total = fp.sum()
    for m, s in scores.items():
        for b in budgets:
            found = 0.0
            for idx in cells:
                k = int(viol_count[idx].sum()) if b == "rule" else int(round(b * len(idx)))
                found += S.expected_found(s[idx], fp[idx], k)
            out[(m, b)] = 100 * found / total
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--boot", type=int, default=S.N_BOOT)
    args = ap.parse_args()
    global viol_count
    d, scores = prepare()
    fp = d["fp"].to_numpy(float)
    viol_count = d["viol"].to_numpy(float)
    cell = d["cell"].to_numpy()
    point = recall_table(cell, fp, scores, BUDGETS)
    pooled = {(m, b): S.fp_recall(d, m, b) for m in METHODS for b in BUDGETS}
    folds = [np.flatnonzero(d["fold"].to_numpy() == f) for f in range(5)]
    y = d["fp"].to_numpy()
    wf_auroc = {m: float(np.mean([roc_auc_score(y[te], scores[m][te]) for te in folds])) for m in METHODS if m != "Random"}

    # image bootstrap of the differences at 10% and 20% (same resampling scheme as screening.bootstrap)
    rng = np.random.default_rng(0)
    images = d["image"].unique()
    rows = d.groupby("image").indices
    dscores = {m: scores[m] for m in {x for pair in DIFFS for x in pair}}
    draws = {(a, b, bud): [] for a, b in DIFFS for bud in (0.10, 0.20)}
    for _ in range(args.boot):
        pick = np.concatenate([rows[im] for im in rng.choice(images, len(images))])
        # duplicated images become separate entries of the same run-fold cell, as in screening.bootstrap
        sub_scores = {m: s[pick] for m, s in dscores.items()}
        global_viol = viol_count
        viol_count = global_viol[pick]
        t = recall_table(cell[pick], fp[pick], sub_scores, (0.10, 0.20))
        viol_count = global_viol
        for a, b in DIFFS:
            for bud in (0.10, 0.20):
                draws[(a, b, bud)].append(t[(a, bud)] - t[(b, bud)])

    res = {"method": f"recovery within held-out folds; image bootstrap, {args.boot} draws, seed 0",
           "recall": {m: {str(b): {"within_fold": point[(m, b)], "pooled": pooled[(m, b)]} for b in BUDGETS} for m in METHODS},
           "within_fold_auroc": wf_auroc,
           "differences": {f"{a} minus {b} @ {bud}": {"points": point[(a, bud)] - point[(b, bud)],
                                                       "ci": [float(x) for x in np.percentile(draws[(a, b, bud)], [2.5, 97.5])]}
                           for a, b in DIFFS for bud in (0.10, 0.20)}}
    (HERE / "within_fold_recovery.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"{'method':<34}" + "".join(f"{str(b):>16}" for b in BUDGETS) + "   (within-fold / pooled)")
    for m in METHODS:
        print(f"{m:<34}" + "".join(f"{point[(m, b)]:8.1f}/{pooled[(m, b)]:<7.1f}" for b in BUDGETS))
    print("within-fold AUROC:", {k: round(v, 3) for k, v in wf_auroc.items()})
    for k, v in res["differences"].items():
        print(f"  {k:<66} {v['points']:+6.2f}  ({v['ci'][0]:+.2f} to {v['ci'][1]:+.2f})")


viol_count = None
if __name__ == "__main__":
    main()
