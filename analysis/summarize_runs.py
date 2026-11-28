"""Collects every finished run in runs/ into one table and prints:
  1. how often each baseline breaks the host rule, next to the labels' own rate (per encoder and training fraction);
  2. baseline vs each rule-loss setting per encoder and fraction: mean +- sd over seeds and same-seed differences;
  3. the host rule applied after prediction (no retraining), for the baseline runs.

Usage:  python -I summarize_runs.py --runs "..\\runs" --out runs_summary.csv
"""
import argparse
import csv
import json
import os
import re
import statistics as st

METRICS = ["mIoU", "IoU ExposedRebars", "IoU Spalling", "IoU Rust",
           "ER outside host %", "ER no rust near %", "ER blobs", "ER false-positive blobs",
           "ER found % (all)", "ER found % (rule-following labels)", "ER found % (rule-breaking labels)",
           "ER px covered % (rule-following labels)", "ER px covered % (rule-breaking labels)"]
POST_TAGS = {"none": "unfiltered", "drop_rule_breaking_regions": "drop rule-breaking regions",
             "keep_only_pixels_inside_host": "keep pixels inside host"}
POST_COLS = ["ER IoU %", "ER precision %", "ER recall %", "false-positive blobs"]


def setting_of(name):
    m = re.search(r"_rulesv2_lam([0-9.]+)_", name)
    if m:
        return f"rules v2 lam={m.group(1)}"
    if re.search(r"_rules_seed", name):
        return "rules v1 (collapsed)"
    return "baseline"


def read_run(path):
    name = os.path.basename(path)
    with open(os.path.join(path, "metrics.json")) as f:
        m = json.load(f)
    cfg = {}
    if os.path.exists(os.path.join(path, "config.json")):
        with open(os.path.join(path, "config.json")) as f:
            cfg = json.load(f)
    row = {"run": name, "setting": setting_of(name), "encoder": cfg.get("ENCODER", "mit_b3"),
           "fraction": cfg.get("TRAIN_FRACTION", 1.0), "seed": cfg.get("SEED", 42),
           "smoke": cfg.get("SMOKE_TEST", "smoke" in name), "mIoU": 100 * m["val_mIoU"]}
    for c in ("ExposedRebars", "Spalling", "Rust"):
        row[f"IoU {c}"] = 100 * m["per_class_iou"][c]
    checks = {c["rule"]: c for c in m["rule_checks"]}
    host = checks.get("ER inside Spalling|Cavity|Rockpocket", {})
    row["ER outside host %"] = host.get("model_violated_pct")
    row["labels outside host %"] = host.get("labels_violated_pct")
    row["ER no rust near %"] = checks.get("Rust within 5% of ER", {}).get("model_violated_pct")
    with open(os.path.join(path, "rule_violations.csv")) as f:
        blobs = {r["source"]: int(r["ER blobs"]) for r in csv.DictReader(f)}
    row["ER blobs"] = blobs.get("Model: all blobs")
    row["ER false-positive blobs"] = blobs.get("Model: false-positive blobs")
    rec = {r["labelled ER blobs"]: r for r in m.get("er_recall", [])}
    for key, label in (("all", "all"), ("inside Spalling|Cavity|Rockpocket", "rule-following labels"),
                       ("outside (the label breaks the rule)", "rule-breaking labels")):
        r = rec.get(key, {})
        row[f"ER found % ({label})"] = r.get("found %")
        if label != "all":
            row[f"ER px covered % ({label})"] = r.get("pixels covered %")
    # metrics.json stores pixel recall rounded to 1 decimal; recompute it from the labelled regions (unrounded)
    blobs_path = os.path.join(path, "er_blobs_labels.csv")
    if os.path.exists(blobs_path):
        with open(blobs_path) as f:
            lab = list(csv.DictReader(f))
        has_cover = bool(lab) and "covered" in lab[0] and all(r["covered"] != "" for r in lab)
        for follows, label in ((True, "rule-following labels"), (False, "rule-breaking labels")) if has_cover else ():
            sel = [r for r in lab if (r["inside_host"] == "True") == follows]
            area = sum(int(r["area"]) for r in sel)
            if area:
                row[f"ER px covered % ({label})"] = 100 * sum(float(r["covered"]) * int(r["area"]) for r in sel) / area
    for r in m.get("posthoc", []):
        tag = POST_TAGS[r["rule applied after prediction"]]
        for col in POST_COLS:
            row[f"post {tag}: {col}"] = r[col]
    # metrics.json stores the unfiltered pixel metrics rounded to 2 decimals; use the pixel counts of the
    # screening re-evaluation (same checkpoint, identical regions) where available
    summary_path = os.path.join(path, "screening_summary.json")
    if os.path.exists(summary_path):
        with open(summary_path) as f:
            er = json.load(f)["areas"]["ExposedRebars"]
        tp, pred, lab_px = er["both_px"], er["pred_px"], er["label_px"]
        row["post unfiltered: ER IoU %"] = 100 * tp / (pred + lab_px - tp)
        row["post unfiltered: ER precision %"] = 100 * tp / pred
        row["post unfiltered: ER recall %"] = 100 * tp / lab_px
    return row


def ms(xs):
    xs = [x for x in xs if x is not None]
    return "-" if not xs else f"{st.mean(xs):.1f}" + (f" +- {st.stdev(xs):.1f}" if len(xs) > 1 else "")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="runs_summary.csv")
    a = ap.parse_args()

    rows = [read_run(os.path.join(a.runs, d)) for d in sorted(os.listdir(a.runs))
            if os.path.exists(os.path.join(a.runs, d, "metrics.json"))]
    rows = [r for r in rows if not r["smoke"]]
    post_fields = [f"post {t}: {c}" for t in POST_TAGS.values() for c in POST_COLS]
    with open(a.out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["run", "setting", "encoder", "fraction", "seed", "labels outside host %"]
                           + METRICS + post_fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    print(f"{len(rows)} finished runs (smoke tests excluded) -> {a.out}\n")
    for r in rows:
        print(f"  {r['run']:<46} {r['setting']:<22} {r['encoder']:<16} frac {r['fraction']:<4} seed {r['seed']}  mIoU {r['mIoU']:.1f}")

    groups = sorted({(r["encoder"], r["fraction"]) for r in rows}, key=lambda g: (g[0], -g[1]))

    print("\n=== 1. Baselines vs labels: ExposedRebars blobs outside Spalling|Cavity|Rockpocket")
    for enc, frac in groups:
        b = [r for r in rows if r["encoder"] == enc and r["fraction"] == frac and r["setting"] == "baseline"]
        if b:
            print(f"  {enc:<16} frac {frac:<4} seeds {sorted(r['seed'] for r in b)}: model {ms([r['ER outside host %'] for r in b])}%"
                  f"   labels {ms([r['labels outside host %'] for r in b])}%   mIoU {ms([r['mIoU'] for r in b])}"
                  f"   ER IoU {ms([r['IoU ExposedRebars'] for r in b])}")

    print("\n=== 2. Baseline vs rule loss (same-seed differences)")
    for enc, frac in groups:
        base = {r["seed"]: r for r in rows if r["encoder"] == enc and r["fraction"] == frac and r["setting"] == "baseline"}
        for setting in sorted({r["setting"] for r in rows if r["encoder"] == enc and r["fraction"] == frac
                               and r["setting"].startswith("rules v2")}):
            rule = {r["seed"]: r for r in rows if r["encoder"] == enc and r["fraction"] == frac and r["setting"] == setting}
            seeds = sorted(set(base) & set(rule))
            print(f"\n  {enc}, fraction {frac}: baseline vs {setting}  (paired seeds: {seeds})")
            print(f"  {'metric':<42} {'baseline':>16} {'rule loss':>16} {'paired diff':>16}  per-seed diffs")
            for k in METRICS:
                d = [rule[s][k] - base[s][k] for s in seeds if rule[s][k] is not None and base[s][k] is not None]
                print(f"  {k:<42} {ms([base[s][k] for s in seeds]):>16} {ms([rule[s][k] for s in seeds]):>16} {ms(d):>16}  "
                      + " ".join(f"{x:+.1f}" for x in d))

    print("\n=== 3. Host rule applied after prediction (baseline runs, no retraining)")
    for enc, frac in groups:
        b = [r for r in rows if r["encoder"] == enc and r["fraction"] == frac and r["setting"] == "baseline"
             and r.get("post unfiltered: ER IoU %") is not None]
        if not b:
            continue
        print(f"\n  {enc}, fraction {frac}, seeds {sorted(r['seed'] for r in b)}")
        print(f"  {'':<28}" + "".join(f"{c:>22}" for c in POST_COLS))
        for tag in POST_TAGS.values():
            print(f"  {tag:<28}" + "".join(f"{ms([r[f'post {tag}: {c}'] for r in b]):>22}" for c in POST_COLS))
    if not any(r.get("post unfiltered: ER IoU %") is not None for r in rows):
        print("  (no run has been evaluated with the after-prediction step yet)")


if __name__ == "__main__":
    main()
