"""Rule consistency as a label-free warning signal for exposed-reinforcement predictions.

Levels analysed (validation split, where labels allow checking the signal):
  region : is a rule-breaking predicted region more likely to be a false positive? (per run, and pooled with a
           bootstrap over images, because all models predict on the same images)
  image  : are predictions in images that contain a rule-breaking region less precise?
  model  : does a model's violation rate track its exposed-rebar quality, and does that survive rule-based training?
  test-dev (no labels): are violation rates measured without labels stable against validation? (needs the
           test-dev notebook's runs/<run>/testdev_summary.json; skipped if absent)

Usage:  python -I label_free_monitor.py
"""
import csv
import json
import statistics as st
import sys
from pathlib import Path

import numpy as np
from scipy.stats import fisher_exact, spearmanr

ROOT = Path(__file__).resolve().parents[2]
RUNS = ROOT / "runs"
N_BOOT = 100000
BASELINES = ["fpn_mit_b3_512", "fpn_resnext50_32x4d_512", "fpn_mit_b3_512_frac10",
             "fpn_mit_b3_512_frac10_baseline_seed43", "fpn_mit_b3_512_frac10_baseline_seed44"]
RULE_RUNS = [f"fpn_mit_b3_512_frac10_rulesv2_lam{l}_seed{s}" for l in (1, 5) for s in (42, 43, 44)]


def rows(run, name):
    with open(RUNS / run / name, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def per_image(run):
    imgs = {}
    for r in rows(run, "er_blobs_model.csv"):
        d = imgs.setdefault(r["image"], {"pred": 0, "fp": 0, "viol": 0, "viol_fp": 0})
        d["pred"] += 1
        fp = r["overlaps_true_er"] == "False"
        viol = r["inside_host"] == "False"
        d["fp"] += fp
        d["viol"] += viol
        d["viol_fp"] += fp and viol
    return imgs


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = {}

    print("=== region level (baselines pooled)")
    a = b = c = d = 0
    by_image, by_run = {}, {}  # counts [violating, violating FP, following, following FP]
    for run in BASELINES:
        for r in rows(run, "er_blobs_model.csv"):
            fp, viol = r["overlaps_true_er"] == "False", r["inside_host"] == "False"
            a += viol and fp
            b += viol and not fp
            c += (not viol) and fp
            d += (not viol) and (not fp)
            for cnt in (by_image.setdefault(r["image"], [0, 0, 0, 0]), by_run.setdefault(run, [0, 0, 0, 0])):
                cnt[0 if viol else 2] += 1
                cnt[1 if viol else 3] += fp
    odds, p = fisher_exact([[a, b], [c, d]])
    out["region"] = {"fp_rate_violating": 100 * a / (a + b), "fp_rate_following": 100 * c / (c + d),
                     "n_violating": a + b, "n_following": c + d, "fisher_p_pooled_not_independent": p,
                     "per_run": {r: {"fp_rate_violating": 100 * n[1] / n[0], "n_violating": n[0],
                                     "fp_rate_following": 100 * n[3] / n[2], "n_following": n[2]} for r, n in by_run.items()}}
    print(f"  false-positive rate: rule-breaking {a}/{a + b} = {100 * a / (a + b):.1f}%, rule-following {c}/{c + d} = "
          f"{100 * c / (c + d):.1f}%  (Fisher p = {p:.2g}, treats the five runs as independent)")
    for r, n in by_run.items():
        print(f"    {r:<42} rule-breaking {100 * n[1] / n[0]:5.1f}% of {n[0]:>3}, rule-following {100 * n[3] / n[2]:5.1f}% of {n[2]:>4}")

    # The five models predict on the same images, so resample whole images (all regions of all runs together).
    counts = np.array(list(by_image.values()), dtype=float)
    draws = counts[np.random.default_rng(0).integers(0, len(counts), (N_BOOT, len(counts)))].sum(axis=1)
    gap = 100 * (draws[:, 1] / draws[:, 0] - draws[:, 3] / draws[:, 2])
    ratio = (draws[:, 1] / draws[:, 0]) / (draws[:, 3] / draws[:, 2])
    out["region"]["image_bootstrap"] = {"n_images": len(counts), "n_draws": N_BOOT,
                                        "gap_points": 100 * (a / (a + b) - c / (c + d)), "gap_ci": list(np.percentile(gap, [2.5, 97.5])),
                                        "ratio": (a / (a + b)) / (c / (c + d)), "ratio_ci": list(np.percentile(ratio, [2.5, 97.5])),
                                        "share_gap_le_0": float(np.mean(gap <= 0))}
    bs = out["region"]["image_bootstrap"]
    print(f"  bootstrap over {len(counts)} images: gap {bs['gap_points']:.1f} points (95% CI {bs['gap_ci'][0]:.1f}--{bs['gap_ci'][1]:.1f}), "
          f"ratio {bs['ratio']:.2f} ({bs['ratio_ci'][0]:.2f}--{bs['ratio_ci'][1]:.2f}), draws with gap <= 0: {bs['share_gap_le_0']:.4f}")

    print("\n=== image level: precision of predicted exposed-rebar regions per image")
    flagged_prec, clean_prec, per_run = [], [], []
    for run in BASELINES:
        imgs = per_image(run)
        f = [1 - v["fp"] / v["pred"] for v in imgs.values() if v["viol"]]
        g = [1 - v["fp"] / v["pred"] for v in imgs.values() if not v["viol"]]
        # precision of the rule-FOLLOWING regions only, in flagged vs clean images (is the whole image less reliable?)
        f_rest = [(v["pred"] - v["viol"] - (v["fp"] - v["viol_fp"]), v["pred"] - v["viol"]) for v in imgs.values() if v["viol"] and v["pred"] > v["viol"]]
        fr = 100 * sum(t for t, _ in f_rest) / max(1, sum(n for _, n in f_rest))
        flagged_prec += f
        clean_prec += g
        per_run.append((run, len(f), 100 * st.mean(f) if f else float("nan"), len(g), 100 * st.mean(g), fr))
        print(f"  {run:<42} images with a rule-breaking region: {len(f):>3} (mean precision {per_run[-1][2]:5.1f}%), "
              f"other images: {len(g):>3} ({per_run[-1][4]:5.1f}%); rule-following regions in flagged images: {fr:5.1f}%")
    out["image"] = {"flagged_mean_precision": 100 * st.mean(flagged_prec), "clean_mean_precision": 100 * st.mean(clean_prec),
                    "n_flagged": len(flagged_prec), "n_clean": len(clean_prec)}
    labels = {"fpn_mit_b3_512": "MiT-B3, 100\\%", "fpn_resnext50_32x4d_512": "ResNeXt-50, 100\\%",
              "fpn_mit_b3_512_frac10": "MiT-B3, 10\\%, seed 42", "fpn_mit_b3_512_frac10_baseline_seed43": "MiT-B3, 10\\%, seed 43",
              "fpn_mit_b3_512_frac10_baseline_seed44": "MiT-B3, 10\\%, seed 44"}
    lines = [f"{labels[r]} & {nf} & {pf:.1f} & {nc} & {pc:.1f} \\\\" for r, nf, pf, nc, pc, _ in per_run]
    lines += ["\\midrule", f"All five runs & {len(flagged_prec)} & {100 * st.mean(flagged_prec):.1f} & {len(clean_prec)} & "
              f"{100 * st.mean(clean_prec):.1f} \\\\"]
    (ROOT / "paper" / "tables" / "tab_monitor.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"  pooled: flagged images {100 * st.mean(flagged_prec):.1f}% (n={len(flagged_prec)}), "
          f"other images {100 * st.mean(clean_prec):.1f}% (n={len(clean_prec)})")

    print("\n=== model level: violation rate vs exposed-rebar quality (validation)")
    model_rows = []
    for run in BASELINES + RULE_RUNS:
        m = json.loads((RUNS / run / "metrics.json").read_text())
        post = {r["rule applied after prediction"]: r for r in m.get("posthoc", [])}
        model_rows.append({"run": run, "kind": "baseline" if run in BASELINES else "rule loss",
                           "violation": m["rule_checks"][0]["model_violated_pct"],
                           "er_iou": 100 * m["per_class_iou"]["ExposedRebars"],
                           "precision": post["none"]["ER precision %"] if post else None})
    for r in model_rows:
        print(f"  {r['run']:<44} {r['kind']:<10} violation {r['violation']:5.1f}%  ER IoU {r['er_iou']:5.1f}%  precision {r['precision']}")
    base = [r for r in model_rows if r["kind"] == "baseline"]
    rho_b = spearmanr([r["violation"] for r in base], [r["er_iou"] for r in base])
    rho_all = spearmanr([r["violation"] for r in model_rows], [r["er_iou"] for r in model_rows])
    out["model"] = {"rows": model_rows, "spearman_baselines": rho_b.statistic, "p_baselines": rho_b.pvalue,
                    "spearman_all": rho_all.statistic, "p_all": rho_all.pvalue}
    print(f"  Spearman(violation, ER IoU): baselines only {rho_b.statistic:+.2f} (p={rho_b.pvalue:.2f}, n={len(base)}); "
          f"including rule-loss runs {rho_all.statistic:+.2f} (p={rho_all.pvalue:.2f}, n={len(model_rows)})")

    td = [(run, json.loads((RUNS / run / "testdev_summary.json").read_text())) for run in BASELINES + RULE_RUNS
          if (RUNS / run / "testdev_summary.json").exists()]
    if td:
        print("\n=== test-dev (no labels): violation rate measured without labels vs validation")
        val = {r["run"]: r for r in model_rows}
        for run, s in td:
            print(f"  {run:<44} test-dev {s['outside_host_pct']:5.1f}% of {s['er_blobs']} regions   validation {val[run]['violation']:5.1f}%")
        rho = spearmanr([s["outside_host_pct"] for _, s in td], [val[r]["violation"] for r, _ in td])
        out["testdev"] = {"rows": [{"run": r, **s} for r, s in td], "spearman_vs_val": rho.statistic, "p": rho.pvalue}
        print(f"  Spearman(test-dev violation, validation violation) = {rho.statistic:+.2f} (p={rho.pvalue:.2g}, n={len(td)})")
    else:
        print("\n(test-dev summaries not found yet: run notebooks/dacl10k_testdev_monitor.ipynb in Colab)")

    (ROOT / "analysis" / "monitor" / "monitor_results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
