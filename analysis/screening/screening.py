"""Rule-based versus confidence-based screening, from the outputs of notebooks/dacl10k_screening.ipynb.

Part A (predictions, validation split): if an inspector reviews a fixed share of a model's predicted exposed-rebar
regions, how many of the false positives does each ordering find?
  random | low confidence | small area | rule (violating first) | rule, then low confidence |
  soft rule (low host probability) | learned without / with the rule (logistic regression, cross-validated by image)
  pooled over the five baselines; 95% intervals from a bootstrap that resamples whole images. Also: AUROC per score,
  sensitivity to stricter false-positive definitions, predicted versus annotated host areas, rule-loss models.
Part B (annotations, audit): among the 2,000 annotated exposed-rebar polygons not seen by the 10% models, how many of
  the audit's errors does each ordering find (rule flag, low model probability, both), for all errors and separately
  for labels that are not reinforcement and for missing neighbouring labels? Errors outside the audited sample are
  estimated by inverse sampling weights (all flagged regions were audited, 100 of the others); intervals from a
  bootstrap that resamples images within each group; undecidable polygons are left out, with a sensitivity check.

Usage:  python -I screening.py            (writes screening_results.json and paper/tables/tab_screening.tex)
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
BASELINES = {"fpn_mit_b3_512": "MiT-B3, 100%", "fpn_resnext50_32x4d_512": "ResNeXt-50, 100%",
             "fpn_mit_b3_512_frac10": "MiT-B3, 10%, seed 42", "fpn_mit_b3_512_frac10_baseline_seed43": "MiT-B3, 10%, seed 43",
             "fpn_mit_b3_512_frac10_baseline_seed44": "MiT-B3, 10%, seed 44"}
RULE_RUNS = [f"fpn_mit_b3_512_frac10_rulesv2_lam{l}_seed{s}" for l in (1, 5) for s in (42, 43, 44)]
BUDGETS = (0.05, 0.10, 0.20, 0.30)
SEEDS = (42, 43, 44)
N_BOOT = 10000
ERRORS = ("missing", "wrong")
TARGETS = {"err": "all annotation errors", "wrong": "labels that are not reinforcement",
           "missing": "reinforcement with a missing neighbouring label"}

# priority scores: higher = reviewed earlier; ties are broken at random (expected value)
METHODS = {
    "Random": lambda d: np.zeros(len(d)),
    "Low confidence": lambda d: -d["mean_p_er"].to_numpy(),
    "Small area": lambda d: -d["area"].to_numpy(float),
    "Rule (violating first)": lambda d: d["viol"].to_numpy(float),
    "Rule, then low confidence": lambda d: 10 * d["viol"].to_numpy(float) - d["mean_p_er"].to_numpy(),
    "Soft rule (low host probability)": lambda d: -d["mean_p_host"].to_numpy(),
    "Learned, without rule": lambda d: d["learned_conf"].to_numpy(),
    "Learned, with rule flag": lambda d: d["learned_flag"].to_numpy(),
    "Learned, with rule": lambda d: d["learned_rule"].to_numpy(),
}
FEATURES = {"learned_conf": ["mean_p_er", "max_p_er", "log_area"],
            "learned_flag": ["mean_p_er", "max_p_er", "log_area", "viol"],   # ablation: the binary rule alone
            "learned_rule": ["mean_p_er", "max_p_er", "log_area", "viol", "mean_p_host"]}
FP_DEFS = {"no overlap (paper)": lambda d: d["frac_on_gt"] == 0, "under 10% on annotation": lambda d: d["frac_on_gt"] < 0.10,
           "under 25% on annotation": lambda d: d["frac_on_gt"] < 0.25, "IoU with annotation under 0.1": lambda d: d["iou_gt"] < 0.10}


def inclusion(score, k):
    """Probability that each item is among the k highest-scoring ones when ties are broken at random."""
    inc = np.zeros(len(score))
    if k <= 0:
        return inc
    order = np.argsort(-score, kind="stable")
    _, start = np.unique(-score[order], return_index=True)  # tie groups in descending score
    bounds = list(start) + [len(score)]
    used = 0
    for a, b in zip(bounds[:-1], bounds[1:]):
        share = min(1.0, (k - used) / (b - a))
        inc[order[a:b]] = share
        used += b - a
        if used >= k:
            break
    return inc


def expected_found(score, value, k):
    """Expected sum of `value` over the k highest-scoring items when ties are broken at random."""
    return float((inclusion(score, k) * value).sum())


def load_predictions(runs_dir, runs):
    frames = []
    for run in runs:
        f = runs_dir / run / "screening_regions.csv"
        if not f.exists():
            sys.exit(f"missing {f}: run notebooks/dacl10k_screening.ipynb first")
        d = pd.read_csv(f)
        d["run"] = run
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    d["viol"] = ~d["inside_host"].astype(bool)
    d["fp"] = ~d["overlaps_true_er"].astype(bool)
    d["log_area"] = np.log(d["area"])
    return d


def add_learned(d, res):
    """Out-of-fold predicted probabilities of logistic regressions (scaling fitted within each training fold);
    folds keep all regions of an image (from every run) together. Also records the AUROC within each held-out fold,
    which does not depend on how comparable the scores of different folds are."""
    folds = list(GroupKFold(5).split(d, groups=d["image"]))
    y = d["fp"].to_numpy()
    res["within_fold_auroc"] = {}
    for col, feats in FEATURES.items():
        x = d[feats].to_numpy(float)
        score = np.full(len(d), np.nan)
        for tr, te in folds:
            m = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(x[tr], y[tr])
            score[te] = m.predict_proba(x[te])[:, 1]
        d[col] = score
    for name in ("Low confidence", "Rule (violating first)", "Learned, without rule", "Learned, with rule flag", "Learned, with rule"):
        s = METHODS[name](d)
        res["within_fold_auroc"][name] = float(np.mean([roc_auc_score(y[te], s[te]) for _, te in folds]))
    return d


def fp_recall(d, method, budget):
    """Pooled share of false positives found when each run's regions are reviewed up to `budget` (a share, or 'rule')."""
    found = total = 0.0
    for _, r in d.groupby("run", sort=False):
        k = int(r["viol"].sum()) if budget == "rule" else int(round(budget * len(r)))
        found += expected_found(METHODS[method](r), r["fp"].to_numpy(float), k)
        total += r["fp"].sum()
    return 100 * found / total


def bootstrap(d, stats, n=N_BOOT, seed=0):
    """Percentile intervals of each stat(resampled regions), resampling whole images with replacement; all stats
    are evaluated on the same draws."""
    rng = np.random.default_rng(seed)
    images = d["image"].unique()
    rows = d.groupby("image").indices
    vals = {k: [] for k in stats}
    for _ in range(n):
        x = d.iloc[np.concatenate([rows[im] for im in rng.choice(images, len(images))])].reset_index(drop=True)
        for k, f in stats.items():
            vals[k].append(f(x))
    return {k: [float(q) for q in np.percentile(v, [2.5, 97.5])] for k, v in vals.items()}


def part_a(runs_dir, res):
    d = add_learned(load_predictions(runs_dir, list(BASELINES)), res)
    print(f"=== part A: {len(d)} predicted regions of the five baselines, {int(d['fp'].sum())} false positives, "
          f"{int(d['viol'].sum())} rule-violating")

    # reproduction of the paper's evaluation
    res["check_vs_paper"] = {}
    for run in BASELINES:
        c = json.loads((runs_dir / run / "screening_summary.json").read_text())["check_vs_paper"]
        res["check_vs_paper"][run] = c
        print(f"  {run:<42} {'identical to the paper' if c['identical'] else 'DIFFERS: paper ' + str(c['stored']) + ' now ' + str(c['now'])}")

    budgets = list(BUDGETS) + ["rule"]
    res["fp_recall"] = {m: {str(b): fp_recall(d, m, b) for b in budgets} for m in METHODS}
    res["auroc"] = {m: float(roc_auc_score(d["fp"], METHODS[m](d))) for m in METHODS if m != "Random"}
    rule_budget = 100 * d["viol"].mean()
    print(f"\n  false positives found (%) when reviewing a share of each run's regions (rule budget = {rule_budget:.1f}%)")
    print(f"  {'method':<36}" + "".join(f"{('rule' if b == 'rule' else f'{100 * b:.0f}%'):>8}" for b in budgets) + "   AUROC")
    for m in METHODS:
        print(f"  {m:<36}" + "".join(f"{res['fp_recall'][m][str(b)]:8.1f}" for b in budgets)
              + (f"   {res['auroc'][m]:.3f}" if m in res["auroc"] else ""))
    print("  AUROC within held-out folds (mean of 5): " + ", ".join(f"{k} {v:.3f}" for k, v in res["within_fold_auroc"].items()))

    # does the rule add to confidence? image-bootstrap intervals of the differences (the out-of-fold scores of the
    # logistic models are held fixed; the models are not refitted in each draw)
    stats = {}
    for b in (0.10, 0.20, "rule"):
        for a_m, b_m in (("Rule, then low confidence", "Low confidence"), ("Rule (violating first)", "Low confidence"),
                         ("Learned, with rule flag", "Learned, without rule"), ("Learned, with rule", "Learned, without rule")):
            if b == "rule" and a_m == "Rule, then low confidence":
                continue  # at the rule's own budget both rule orderings review exactly the violating regions
            stats[f"{a_m} minus {b_m} @ {b}"] = lambda x, a_m=a_m, b_m=b_m, b=b: fp_recall(x, a_m, b) - fp_recall(x, b_m, b)
    for a_m, b_m in (("Learned, with rule flag", "Learned, without rule"), ("Learned, with rule", "Learned, without rule"),
                     ("Rule, then low confidence", "Low confidence")):
        stats[f"AUROC {a_m} minus {b_m}"] = lambda x, a_m=a_m, b_m=b_m: (roc_auc_score(x["fp"], METHODS[a_m](x))
                                                                         - roc_auc_score(x["fp"], METHODS[b_m](x)))
    cis = bootstrap(d, stats)
    diffs = {k: {"points": float(f(d)), "ci": cis[k]} for k, f in stats.items()}
    res["differences"] = diffs
    print("\n  differences (percentage points of false positives found, or AUROC), 95% image-bootstrap interval")
    for k, v in diffs.items():
        print(f"  {k:<72} {v['points']:+7.3f}  ({v['ci'][0]:+.3f} to {v['ci'][1]:+.3f})")

    # stricter false-positive definitions
    res["fp_definitions"] = {}
    print("\n  false-positive definitions: FP rate violating vs following; AUROC of rule and of confidence")
    for name, f in FP_DEFS.items():
        x = d.assign(fp=f(d))
        v, fo = x[x["viol"]], x[~x["viol"]]
        r = {"fp_violating": 100 * v["fp"].mean(), "fp_following": 100 * fo["fp"].mean(),
             "auroc_rule": float(roc_auc_score(x["fp"], x["viol"])), "auroc_confidence": float(roc_auc_score(x["fp"], -x["mean_p_er"]))}
        res["fp_definitions"][name] = r
        print(f"  {name:<32} {r['fp_violating']:5.1f}% vs {r['fp_following']:5.1f}%   AUROC rule {r['auroc_rule']:.3f}, "
              f"confidence {r['auroc_confidence']:.3f}")

    # rule-loss models: does the rule still separate false positives?
    rl = load_predictions(runs_dir, RULE_RUNS) if all((runs_dir / r / "screening_regions.csv").exists() for r in RULE_RUNS) else None
    if rl is not None:
        res["rule_loss_models"] = {"regions": len(rl), "fp_violating": float(100 * rl[rl["viol"]]["fp"].mean()),
                                   "fp_following": float(100 * rl[~rl["viol"]]["fp"].mean()),
                                   "auroc_rule": float(roc_auc_score(rl["fp"], rl["viol"])),
                                   "auroc_confidence": float(roc_auc_score(rl["fp"], -rl["mean_p_er"]))}
        print("\n  rule-loss models (6 runs):", {k: round(v, 3) for k, v in res["rule_loss_models"].items()})

    # predicted versus annotated pixel areas
    res["areas"] = {}
    print("\n  predicted / annotated pixels (validation)")
    for run in list(BASELINES) + RULE_RUNS:
        f = runs_dir / run / "screening_summary.json"
        if f.exists():
            a = json.loads(f.read_text())["areas"]
            res["areas"][run] = {k: v["pred_px"] / max(1, v["label_px"]) for k, v in a.items()}
            print(f"  {run:<44} " + "  ".join(f"{k.split(' ')[0]} {v:.2f}" for k, v in res["areas"][run].items()))
    return d


def part_b(analysis_dir, audit_dir, res, verdicts="round2/verdicts_reviewer1.csv"):
    f = analysis_dir / "annotation_confidence.csv"
    if not f.exists():
        print(f"\n(part B skipped: {f} not found)")
        return
    a = pd.read_csv(f)
    a["p"] = a[[f"mean_p_er_{s}" for s in SEEDS]].mean(axis=1)  # mean of the three 10% models
    key = pd.read_csv(audit_dir / "audit_key.csv")[["review_id", "image", "region", "group"]]
    ver = pd.read_csv(audit_dir / verdicts, encoding="utf-8-sig")[["review_id", "verdict"]]
    a = a.merge(key.merge(ver, on="review_id", how="left"), on=["image", "region"], how="left")
    a = a[~a["in_subset"].astype(bool)].reset_index(drop=True)
    a["flagged"] = a["flagged"].astype(bool)
    assert (a["group"].isna() | ((a["group"] == "flagged") == a["flagged"])).all(), "audit key and region list disagree"
    a["decided"] = a["verdict"].notna() & (a["verdict"] != "unsure")
    a["err"] = a["verdict"].isin(ERRORS)
    a["wrong"] = a["verdict"] == "wrong"
    a["missing"] = a["verdict"] == "missing"
    n_f, n_c = int(a["flagged"].sum()), int((~a["flagged"]).sum())
    dec_f, dec_c = a[a["decided"] & a["flagged"]], a[a["decided"] & ~a["flagged"]]
    print(f"\n=== part B: {len(a)} annotated polygons unseen by the 10% models ({n_f} flagged, {n_c} not); "
          f"audited and decided: {len(dec_f)} flagged, {len(dec_c)} controls")
    res["annotations"] = {"polygons": len(a), "flagged": n_f, "not_flagged": n_c,
                          "decided_flagged": len(dec_f), "decided_controls": len(dec_c)}

    # within the audited groups: does a low model probability point to errors of each type?
    for name, grp in (("flagged", dec_f), ("controls", dec_c)):
        r = {}
        for target in TARGETS:
            if grp[target].nunique() == 2:
                r[f"auroc_{target}"] = float(roc_auc_score(grp[target], -grp["p"]))
        low = grp["p"] < grp["p"].median()
        r["error_rate_low_half"], r["error_rate_high_half"] = 100 * grp[low]["err"].mean(), 100 * grp[~low]["err"].mean()
        res["annotations"][f"within_{name}"] = r
        print(f"  within audited {name}: " + ", ".join(f"{k} {v:.3f}" for k, v in r.items()))

    # Estimator. Stratum g (flagged / not flagged) holds N_g polygons, of which the decided audited set D_g has an
    # observed error indicator e_i; weight w_i = N_g / |D_g| (Horvitz-Thompson, assuming the decided polygons are a
    # random subsample of their stratum). A review order and budget k give each polygon the probability pi_i(k) of
    # being among the first k (ties, e.g. within a rule group, broken at random). Share of errors found =
    # sum_i w_i e_i pi_i(k) / sum_i w_i e_i.
    groups = {"flagged": a["flagged"].to_numpy(), "not": ~a["flagged"].to_numpy()}
    N = {g: int(m.sum()) for g, m in groups.items()}

    def weights(sel):
        w = np.zeros(len(a))
        for g, m in groups.items():
            w[sel & m] = N[g] / (sel & m).sum()
        return w

    orders = {"Random": np.zeros(len(a)), "Rule (flagged first)": a["flagged"].to_numpy(float),
              "Low model probability": -a["p"].to_numpy(),
              "Rule, then low model probability": 10 * a["flagged"].to_numpy(float) - a["p"].to_numpy()}
    inc = {(m, b): inclusion(s, int(round(b * len(a)))) for m, s in orders.items() for b in BUDGETS}
    share = lambda w, e, m, b: 100 * (inc[(m, b)] * w * e).sum(-1) / (w * e).sum(-1)
    dec = a["decided"].to_numpy()
    w = weights(dec)

    # bootstrap clustered by image: within each stratum, resample the images that hold decided audited polygons and
    # take all of their decided polygons of that stratum; the weights are rescaled to the stratum size
    rng = np.random.default_rng(0)
    boot_w = np.zeros((N_BOOT, len(a)))
    for g, m in groups.items():
        rows = pd.Series(np.flatnonzero(dec & m)).groupby(a["image"].to_numpy()[dec & m]).apply(list).tolist()
        for i in range(N_BOOT):
            pick = np.concatenate([rows[j] for j in rng.integers(0, len(rows), len(rows))])
            np.add.at(boot_w[i], pick, N[g] / len(pick))

    res["annotations"]["errors_found"], res["annotations"]["differences"] = {}, {}
    for target, label in TARGETS.items():
        e = a[target].to_numpy(float)
        print(f"  estimated share of errors found (%), {label}: " + "   ".join(f"{100 * b:.0f}%" for b in BUDGETS))
        for method in orders:
            row = res["annotations"]["errors_found"].setdefault(method, {})
            for b in BUDGETS:
                ci = [float(x) for x in np.percentile(share(boot_w, e, method, b), [2.5, 97.5])]
                row[f"{target}@{b}"] = {"pct": float(share(w, e, method, b)), "ci": ci}
            print(f"    {method:<36}" + "".join(f"{row[f'{target}@{b}']['pct']:7.1f}" for b in BUDGETS))
        for m1, m2 in (("Rule (flagged first)", "Low model probability"), ("Rule, then low model probability", "Rule (flagged first)")):
            for b in (0.10, 0.20):
                draws = share(boot_w, e, m1, b) - share(boot_w, e, m2, b)
                point = float(share(w, e, m1, b) - share(w, e, m2, b))
                ci = [float(x) for x in np.percentile(draws, [2.5, 97.5])]
                res["annotations"]["differences"][f"{target}: {m1} minus {m2} @ {b}"] = {"points": point, "ci": ci}
                print(f"    {m1} minus {m2} @ {100 * b:.0f}%: {point:+.1f} ({ci[0]:+.1f} to {ci[1]:+.1f})")

    # sensitivity: polygons that could not be decided counted as errors, or as correct, instead of left out
    res["annotations"]["unsure_sensitivity"] = {}
    aud = a["verdict"].notna().to_numpy()
    for name, e in (("unsure as errors", (a["err"] | (a["verdict"] == "unsure")).to_numpy(float)),
                    ("unsure as correct", a["err"].to_numpy(float))):
        wa = weights(aud)
        r = {str(b): {m: float(share(wa, e, m, b)) for m in ("Rule (flagged first)", "Low model probability")} for b in (0.10, 0.20)}
        res["annotations"]["unsure_sensitivity"][name] = r
        print(f"  {name}: " + "; ".join(f"{100 * float(b):.0f}%: rule {v['Rule (flagged first)']:.1f}, model {v['Low model probability']:.1f}"
                                        for b, v in r.items()))


def write_table(res, tables_out):
    """Rows of the screening tables: predicted regions (false positives found) and annotated polygons (errors found
    per error type, with 95% bootstrap intervals)."""
    show = {"Random": "Random", "Low confidence": "Lowest confidence first", "Small area": "Smallest region first",
            "Rule (violating first)": "Rule-violating first", "Rule, then low confidence": "Rule-violating first, then lowest confidence",
            "Learned, without rule": "Logistic model: confidence, size",
            "Learned, with rule flag": "Logistic model: confidence, size, rule flag",
            "Learned, with rule": "Logistic model: confidence, size, rule flag, host probability"}
    lines = []
    for m, label in show.items():
        cells = [f"{res['fp_recall'][m][str(b)]:.1f}" for b in (0.10, 0.20, 0.30)]
        auc = f"{res['auroc'][m]:.2f}" if m in res["auroc"] else "0.50"
        lines.append(f"{label} & " + " & ".join(cells) + f" & {auc} \\\\")
    Path(tables_out, "tab_screening.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    if "annotations" in res and "errors_found" in res["annotations"]:
        show = {"Rule (flagged first)": "Rule-violating first", "Low model probability": "Lowest model probability first",
                "Rule, then low model probability": "Rule-violating first, then lowest probability"}
        lines = []
        for target, label in TARGETS.items():
            if lines:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{4}}{{l}}{{\\emph{{{label[0].upper() + label[1:]}}}}} \\\\")
            for m, name in show.items():
                r = res["annotations"]["errors_found"][m]
                cells = [f"{r[f'{target}@{b}']['pct']:.1f} ({r[f'{target}@{b}']['ci'][0]:.1f}--{r[f'{target}@{b}']['ci'][1]:.1f})"
                         for b in (0.10, 0.20, 0.30)]
                lines.append(f"{name} & " + " & ".join(cells) + " \\\\")
        Path(tables_out, "tab_screening_labels.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs-dir", default=str(ROOT / "runs"))
    ap.add_argument("--analysis-dir", default=str(HERE))
    ap.add_argument("--audit-dir", default=str(ROOT / "analysis" / "audit"))
    ap.add_argument("--tables-out", default=str(ROOT / "paper" / "tables"))
    ap.add_argument("--verdicts", default="round2/verdicts_reviewer1.csv",
                    help="verdict file (review_id, verdict, note) relative to --audit-dir for part B; the paper runs this once per "
                         "reviewer with --results round2/screening_reviewerN.json, and round2_analysis.py writes the table")
    ap.add_argument("--results", default=str(HERE / "screening_results.json"))
    a = ap.parse_args()
    res = {"verdicts": a.verdicts}
    part_a(Path(a.runs_dir), res)
    part_b(Path(a.analysis_dir), Path(a.audit_dir), res, a.verdicts)
    write_table(res, a.tables_out)
    Path(a.results).write_text(json.dumps(res, indent=2), encoding="utf-8")
    print(f"\nwrote {a.results} and {Path(a.tables_out, 'tab_screening.tex')}")


if __name__ == "__main__":
    main()
