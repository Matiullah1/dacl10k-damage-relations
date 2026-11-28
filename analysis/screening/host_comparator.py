"""Host-aware comparator for finding annotation errors (part C of notebooks/dacl10k_screening.ipynb).

The paper's model comparator (lowest predicted exposed-rebar probability) only asks whether a polygon looks like
reinforcement; the rule also checks the neighbouring labels. This script adds model scores that look at the
neighbouring classes too, and compares them with the rule on the same 1,868 polygons, audit verdicts, review budgets,
inverse sampling weights and image bootstrap as part B of screening.py.

Orderings, fixed before the data were seen (higher score = reviewed earlier):
  Rule (flagged first)                 the rule, as in the paper
  Low model probability                1 - predicted exposed-rebar probability, as in the paper
  Host gap (model)                     PRIMARY host-aware score: mean over the polygon of the predicted host probability
                                       (spalling | cavity | rock pocket) on pixels without an annotated host,
                                       i.e. host damage the model sees but the label lacks
  Model combined                       mean of the percentile ranks of the two model scores (nothing is fitted)
  Rule, then model combined            rule-violating polygons first, each group ordered by the combined model score
Sensitivity (reported, not used for the main comparison):
  Host gap, polygon and ring           the host gap over the polygon plus a ring of 2.5% of the image side
  Context gap (host or rust)           the larger of the host gap and the corresponding rust gap
All model scores are means over the three 10% models.

The existing orderings must reproduce screening_reviewerN.json exactly (checked).
Usage:  python -I host_comparator.py [--host-csv annotation_host.csv]   (writes host_comparator_reviewerN.json)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from screening import BUDGETS, ERRORS, N_BOOT, SEEDS, TARGETS, inclusion  # noqa: E402

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
AUDIT = ROOT / "analysis" / "audit"
MAIN = ["Rule (flagged first)", "Low model probability", "Host gap (model)", "Model combined", "Rule, then model combined"]
SENSITIVITY = ["Host gap, polygon and ring", "Context gap (host or rust)"]
CHECK = ["Rule (flagged first)", "Low model probability", "Rule, then low model probability"]


def load(host_csv, verdicts):
    a = pd.read_csv(HERE / "annotation_confidence.csv")
    h = pd.read_csv(host_csv)
    a = a.merge(h, on=["image", "split", "region"], how="left", validate="one_to_one")
    assert a["n_in"].notna().all(), "annotation_host.csv does not cover every polygon"
    a["p"] = a[[f"mean_p_er_{s}" for s in SEEDS]].mean(axis=1)
    mean_over_seeds = lambda f: np.mean([f(s) for s in SEEDS], axis=0)
    a["hostgap_in"] = mean_over_seeds(lambda s: a[f"hostgap_in_sum_{s}"] / a["n_in"])
    a["hostgap_nb"] = mean_over_seeds(lambda s: (a[f"hostgap_in_sum_{s}"] + a[f"hostgap_ring_sum_{s}"]) / (a["n_in"] + a["n_ring"]))
    a["rustgap_in"] = mean_over_seeds(lambda s: a[f"rustgap_in_sum_{s}"] / a["n_in"])
    key = pd.read_csv(AUDIT / "audit_key.csv")[["review_id", "image", "region", "group"]]
    ver = pd.read_csv(AUDIT / verdicts, encoding="utf-8-sig")[["review_id", "verdict"]]
    a = a.merge(key.merge(ver, on="review_id", how="left"), on=["image", "region"], how="left")
    a = a[~a["in_subset"].astype(bool)].reset_index(drop=True)   # polygons the 10% models had not seen
    a["flagged"] = a["flagged"].astype(bool)
    a["decided"] = a["verdict"].notna() & (a["verdict"] != "unsure")
    a["err"] = a["verdict"].isin(ERRORS)
    a["wrong"] = a["verdict"] == "wrong"
    a["missing"] = a["verdict"] == "missing"
    # rank-based combination over the 1,868 polygons (percentile ranks in (0, 1]); no parameters are fitted
    a["combined"] = (rankdata(-a["p"]) + rankdata(a["hostgap_in"])) / (2 * len(a))
    return a


def orders(a):
    f = a["flagged"].to_numpy(float)
    return {"Random": np.zeros(len(a)), "Rule (flagged first)": f, "Low model probability": -a["p"].to_numpy(),
            "Rule, then low model probability": 10 * f - a["p"].to_numpy(),
            "Host gap (model)": a["hostgap_in"].to_numpy(), "Model combined": a["combined"].to_numpy(),
            "Rule, then model combined": 10 * f + a["combined"].to_numpy(),
            "Host gap, polygon and ring": a["hostgap_nb"].to_numpy(),
            "Context gap (host or rust)": np.maximum(a["hostgap_in"], a["rustgap_in"]).to_numpy()}


def analyse(a):
    """Estimator and bootstrap exactly as in screening.part_b (same weights, inclusion, seed and draw order)."""
    groups = {"flagged": a["flagged"].to_numpy(), "not": ~a["flagged"].to_numpy()}
    N = {g: int(m.sum()) for g, m in groups.items()}
    dec = a["decided"].to_numpy()
    w = np.zeros(len(a))
    for g, m in groups.items():
        w[dec & m] = N[g] / (dec & m).sum()
    rng = np.random.default_rng(0)
    boot_w = np.zeros((N_BOOT, len(a)))
    for g, m in groups.items():
        rows = pd.Series(np.flatnonzero(dec & m)).groupby(a["image"].to_numpy()[dec & m]).apply(list).tolist()
        for i in range(N_BOOT):
            pick = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
            np.add.at(boot_w[i], pick, N[g] / len(pick))
    od = orders(a)
    inc = {(m, b): inclusion(s, int(round(b * len(a)))) for m, s in od.items() for b in BUDGETS}
    share = lambda ww, e, m, b: 100 * (inc[(m, b)] * ww * e).sum(-1) / (ww * e).sum(-1)
    res = {"errors_found": {}, "differences": {}, "within_flagged_auroc": {}, "within_all_decided_auroc": {}}
    for target in TARGETS:
        e = a[target].to_numpy(float)
        for m in od:
            row = res["errors_found"].setdefault(m, {})
            for b in BUDGETS:
                row[f"{target}@{b}"] = {"pct": float(share(w, e, m, b)),
                                        "ci": [float(x) for x in np.percentile(share(boot_w, e, m, b), [2.5, 97.5])]}
        for m1, m2 in (("Host gap (model)", "Rule (flagged first)"), ("Model combined", "Rule (flagged first)"),
                       ("Rule, then model combined", "Rule (flagged first)"), ("Model combined", "Low model probability"),
                       ("Host gap (model)", "Low model probability")):
            for b in (0.10, 0.20):
                draws = share(boot_w, e, m1, b) - share(boot_w, e, m2, b)
                res["differences"][f"{target}: {m1} minus {m2} @ {b}"] = {
                    "points": float(share(w, e, m1, b) - share(w, e, m2, b)),
                    "ci": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}
    # discrimination among audited, decided polygons (no weights): does the score separate errors from correct labels?
    for name, sel in (("within_flagged_auroc", a["decided"] & a["flagged"]), ("within_all_decided_auroc", a["decided"])):
        g = a[sel]
        for m in ("Low model probability", "Host gap (model)", "Model combined", "Host gap, polygon and ring", "Context gap (host or rust)"):
            s = orders(g)[m]
            res[name][m] = {t: float(roc_auc_score(g[t], s)) for t in TARGETS if g[t].nunique() == 2}
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--host-csv", default=str(HERE / "annotation_host.csv"))
    ap.add_argument("--out-dir", default=str(HERE))
    args = ap.parse_args()
    if not Path(args.host_csv).exists():
        sys.exit(f"missing {args.host_csv}: run part C of notebooks/dacl10k_screening.ipynb first")
    for n in (1, 2):
        a = load(args.host_csv, f"round2/verdicts_reviewer{n}.csv")
        res = analyse(a)
        # reproduction check against the paper's screening results for the same reviewer
        ref = json.loads((AUDIT / "round2" / f"screening_reviewer{n}.json").read_text(encoding="utf-8"))["annotations"]["errors_found"]
        for m in CHECK:
            for k, v in ref[m].items():
                mine = res["errors_found"][m][k]
                assert abs(mine["pct"] - v["pct"]) < 1e-9 and np.allclose(mine["ci"], v["ci"], atol=1e-9), f"{m} {k} differs from the paper"
        res["reproduces_paper"] = True
        res["polygons"] = len(a)
        Path(args.out_dir, f"host_comparator_reviewer{n}.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
        print(f"=== reviewer {n}: {len(a)} polygons; existing orderings reproduce screening_reviewer{n}.json exactly")
        for target, label in TARGETS.items():
            print(f"  errors found (%), {label}:   10%            20%")
            for m in MAIN + SENSITIVITY:
                r = res["errors_found"][m]
                cell = lambda b: f"{r[f'{target}@{b}']['pct']:5.1f} ({r[f'{target}@{b}']['ci'][0]:4.1f}-{r[f'{target}@{b}']['ci'][1]:5.1f})"
                print(f"    {m:<30} {cell(0.10)}  {cell(0.20)}")
        print("  differences at 10% (points, 95% interval):")
        for k, v in res["differences"].items():
            if k.endswith("@ 0.1"):
                print(f"    {k:<66} {v['points']:+6.1f} ({v['ci'][0]:+.1f} to {v['ci'][1]:+.1f})")
        print("  AUROC within audited rule-violating polygons:", {m: {t: round(x, 2) for t, x in v.items()} for m, v in res["within_flagged_auroc"].items()})


if __name__ == "__main__":
    main()
