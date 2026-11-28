"""Turns exported audit verdicts into the paper's audit results.

Inputs
  audit_key.csv            group (flagged/control) and rule flags per review_id (written by build_audit.py)
  --verdicts FILE          audit_verdicts.csv exported from review.html (review_id, verdict, note, reviewed_at)
  --second FILE            optional: a second reviewer's export of the same page, for Cohen's kappa
Outputs
  <paper>/tables/tab_audit.tex     rows of the audit table in main.tex
  audit_results.json               every number below, for the text
  audit_merged.csv                 key + verdicts in one file
  printed summary with suggested wording for the abstract and results

Usage:  python -I analyze_audit.py --verdicts audit_verdicts.csv [--second audit_verdicts_reviewer2.csv]
"""
import argparse
import csv
import json
import math
import re
import sys
from pathlib import Path

from scipy.stats import fisher_exact, norm

Z95 = norm.ppf(0.975)
HERE = Path(__file__).resolve().parent
VERDICTS = {"ok": "Labels correct", "missing": "A label is missing",
            "wrong": "Exposed-reinforcement label is wrong",
            "other_missing": "Other label missing (not counted)",  # set by finalize_verdicts.py (strict definition)
            "unsure": "Cannot be decided"}
ERRORS = ("missing", "wrong")
NOTE_TYPES = [("beside", r"beside"), ("hollow", r"hollow"), ("nail / tie / wire", r"nail|tie|wire|anchor|bolt"),
              ("weathering / erosion", r"weather|erosion|washout"), ("spalling", r"spall"), ("uncertain (?)", r"\?")]
TOTAL_REGIONS = 2000  # exposed-reinforcement polygons checked by build_audit.py (train + validation)


def wilson(k, n, z=Z95):
    if n == 0:
        return float("nan"), float("nan"), float("nan")
    p = k / n
    den = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * p, 100 * (centre - half), 100 * (centre + half)


def read(path):
    with open(path, newline="", encoding="utf-8-sig") as f:
        return list(csv.DictReader(f))


def load_verdicts(path):
    rows = {r["review_id"]: r for r in read(path)}
    bad = {r["verdict"] for r in rows.values() if r["verdict"] and r["verdict"] not in VERDICTS}
    if bad:
        sys.exit(f"unknown verdict values in {path}: {bad}")
    return rows


def kappa(a, b, cats):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pe = sum((a.count(c) / n) * (b.count(c) / n) for c in cats)
    return float("nan") if pe == 1 else (po - pe) / (1 - pe)


def fmt(p, lo, hi):
    return "--" if math.isnan(p) else f"{p:.1f} ({lo:.1f}--{hi:.1f})"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--verdicts", required=True)
    ap.add_argument("--second")
    ap.add_argument("--key", default=str(HERE / "audit_key.csv"))
    ap.add_argument("--tables-out", default=str(HERE.parents[1] / "paper" / "tables"))
    ap.add_argument("--out", default=str(HERE))
    a = ap.parse_args()

    key = {r["review_id"]: r for r in read(a.key)}
    v1 = load_verdicts(a.verdicts)
    missing_ids = set(v1) - set(key)
    if missing_ids:
        sys.exit(f"{len(missing_ids)} review ids in the verdicts are not in the key (wrong audit_key.csv?)")
    reviewed = [rid for rid in key if v1.get(rid, {}).get("verdict")]
    groups = {"flagged": [rid for rid in reviewed if key[rid]["group"] == "flagged"],
              "control": [rid for rid in reviewed if key[rid]["group"] == "control"]}
    totals = {g: sum(r["group"] == g for r in key.values()) for g in ("flagged", "control")}
    res = {"reviewed": {g: len(ids) for g, ids in groups.items()}, "available": totals, "verdicts": {}, "notes": {}}

    print(f"reviewed {len(reviewed)} of {len(key)} items: flagged {len(groups['flagged'])}/{totals['flagged']}, "
          f"controls {len(groups['control'])}/{totals['control']}")
    if len(reviewed) < len(key):
        print("  (partial review: the review order is random, so the reviewed items are a random sample of each group)")

    # verdict shares
    print("\nverdict shares, % (95% Wilson CI)")
    print(f"  {'verdict':<40}{'rule-violating':>26}{'controls':>26}")
    for v, label in VERDICTS.items():
        res["verdicts"][v] = {}
        cells = []
        for g, ids in groups.items():
            k = sum(v1[r]["verdict"] == v for r in ids)
            p, lo, hi = wilson(k, len(ids))
            res["verdicts"][v][g] = {"k": k, "n": len(ids), "pct": p, "ci": [lo, hi]}
            cells.append(f"{k:>4}  {fmt(p, lo, hi):>20}")
        print(f"  {label:<40}" + "".join(f"{c:>26}" for c in cells))

    # annotation-error rate among decided items, and sensitivity bounds for "cannot be decided"
    err = {}
    for g, ids in groups.items():
        decided = [r for r in ids if v1[r]["verdict"] != "unsure"]
        k = sum(v1[r]["verdict"] in ERRORS for r in decided)
        unsure = len(ids) - len(decided)
        p, lo, hi = wilson(k, len(decided))
        err[g] = {"k": k, "n_decided": len(decided), "pct": p, "ci": [lo, hi], "unsure": unsure,
                  "if_unsure_all_errors": 100 * (k + unsure) / len(ids) if ids else float("nan"),
                  "if_unsure_all_correct": 100 * k / len(ids) if ids else float("nan")}
    res["error_rate"] = err
    if all(err[g]["n_decided"] for g in err):
        table = [[err["flagged"]["k"], err["flagged"]["n_decided"] - err["flagged"]["k"]],
                 [err["control"]["k"], err["control"]["n_decided"] - err["control"]["k"]]]
        odds, p_fisher = fisher_exact(table)
        ratio = err["flagged"]["pct"] / err["control"]["pct"] if err["control"]["pct"] else float("inf")
        res["flagged_vs_control"] = {"fisher_p": p_fisher, "odds_ratio": odds, "rate_ratio": ratio}
        print(f"\nannotation errors (missing label or wrong label) among decided items:")
        for g in ("flagged", "control"):
            e = err[g]
            print(f"  {g:<8} {e['k']}/{e['n_decided']} = {fmt(e['pct'], *e['ci'])}%   "
                  f"(if all {e['unsure']} 'cannot be decided' were errors: {e['if_unsure_all_errors']:.1f}%, "
                  f"if all were correct: {e['if_unsure_all_correct']:.1f}%)")
        print(f"  rate ratio {ratio:.2f}, Fisher exact p = {p_fisher:.2g}")

        # estimated share of erroneous exposed-reinforcement annotations in the whole dataset
        n_flag = totals["flagged"]
        w1, w2 = n_flag / TOTAL_REGIONS, (TOTAL_REGIONS - n_flag) / TOTAL_REGIONS
        p1, p2 = err["flagged"]["pct"] / 100, err["control"]["pct"] / 100
        est = w1 * p1 + w2 * p2
        se = math.sqrt(w1 ** 2 * p1 * (1 - p1) / err["flagged"]["n_decided"] + w2 ** 2 * p2 * (1 - p2) / err["control"]["n_decided"])
        res["dataset_error_estimate"] = {"pct": 100 * est, "ci": [100 * max(0, est - 1.96 * se), 100 * min(1, est + 1.96 * se)],
                                         "share_of_errors_in_flagged": 100 * w1 * p1 / est if est else float("nan")}
        d = res["dataset_error_estimate"]
        print(f"  estimated share of erroneous exposed-reinforcement annotations in train+val: {d['pct']:.1f}% "
              f"(95% CI {d['ci'][0]:.1f}--{d['ci'][1]:.1f}); {d['share_of_errors_in_flagged']:.0f}% of these lie in the "
              f"{100 * w1:.0f}% of regions the rules flag")
        # split: the region is not reinforcement ("wrong") vs reinforcement with a neighbouring label missing
        for kind in ERRORS:
            q = {g: sum(v1[r]["verdict"] == kind for r in groups[g]) / err[g]["n_decided"] for g in groups}
            d[f"pct_{kind}"] = 100 * (w1 * q["flagged"] + w2 * q["control"])
            print(f"    of which '{kind}': {d[f'pct_{kind}']:.1f}% (flagged {100 * q['flagged']:.1f}%, controls {100 * q['control']:.1f}%)")

    # by flag type
    print("\nflagged regions by rule broken (annotation errors among decided items):")
    for name, cond in (("host rule only", lambda r: r["flag_no_host"] == "True" and r["flag_no_rust"] == "False"),
                       ("rust rule only", lambda r: r["flag_no_host"] == "False" and r["flag_no_rust"] == "True"),
                       ("both rules", lambda r: r["flag_no_host"] == "True" and r["flag_no_rust"] == "True"),
                       ("host rule, mostly inside a hollow area", lambda r: r["flag_no_host"] == "True" and float(r["inside_hollowareas"]) >= 0.5)):
        ids = [r for r in groups["flagged"] if cond(key[r]) and v1[r]["verdict"] != "unsure"]
        k = sum(v1[r]["verdict"] in ERRORS for r in ids)
        print(f"  {name:<40} {k:>3}/{len(ids):<3} = {fmt(*wilson(k, len(ids)))}%")

    # notes
    print("\nnotes by type (counts per verdict; an item can match several types)")
    for t, pat in NOTE_TYPES:
        res["notes"][t] = {}
        line = []
        for g, ids in groups.items():
            hits = [r for r in ids if re.search(pat, v1[r].get("note", ""), re.I)]
            by_v = {v: sum(v1[r]["verdict"] == v for r in hits) for v in VERDICTS}
            res["notes"][t][g] = by_v
            line.append(f"{g} {len(hits):>3} (" + ", ".join(f"{v} {c}" for v, c in by_v.items() if c) + ")")
        print(f"  {t:<24} " + "   ".join(line))

    # second reviewer
    if a.second:
        v2 = load_verdicts(a.second)
        both = [r for r in key if v1.get(r, {}).get("verdict") and v2.get(r, {}).get("verdict")]
        if both:
            x, y = [v1[r]["verdict"] for r in both], [v2[r]["verdict"] for r in both]
            k4 = kappa(x, y, list(VERDICTS))
            xb, yb = ["err" if v in ERRORS else "ok" for v in x], ["err" if v in ERRORS else "ok" for v in y]
            k2 = kappa(xb, yb, ["err", "ok"])
            agree = 100 * sum(p == q for p, q in zip(x, y)) / len(both)
            res["agreement"] = {"n": len(both), "percent_agreement": agree, "kappa_4": k4, "kappa_error_vs_not": k2}
            print(f"\nreviewer agreement on {len(both)} items: {agree:.1f}% identical verdicts, Cohen's kappa {k4:.2f} "
                  f"(four verdicts), {k2:.2f} (error vs no error)")

    # outputs
    out_tab = Path(a.tables_out)
    out_tab.mkdir(parents=True, exist_ok=True)
    rows = []
    for v, label in VERDICTS.items():
        cells = [fmt(res["verdicts"][v][g]["pct"], *res["verdicts"][v][g]["ci"]) for g in ("flagged", "control")]
        rows.append(f"{label} & {cells[0]} & {cells[1]} \\\\")
    rows.append("\\midrule")
    rows.append("Annotation error, decided items$^{a}$ & " + " & ".join(fmt(err[g]["pct"], *err[g]["ci"]) for g in ("flagged", "control")) + " \\\\")
    rows.append("\\midrule")
    rows.append(f"Reviewed regions & {len(groups['flagged'])} of {totals['flagged']} & {len(groups['control'])} of {totals['control']} \\\\")
    (out_tab / "tab_audit.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    Path(a.out, "audit_results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    with open(Path(a.out, "audit_merged.csv"), "w", newline="", encoding="utf-8") as f:
        fields = list(next(iter(key.values())).keys()) + ["verdict", "note"]
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for rid, r in key.items():
            w.writerow({**r, "verdict": v1.get(rid, {}).get("verdict", ""), "note": v1.get(rid, {}).get("note", "")})
    print(f"\nwrote {out_tab / 'tab_audit.tex'}, audit_results.json, audit_merged.csv")

    if "flagged_vs_control" in res:
        f, c = err["flagged"], err["control"]
        print("\nsuggested wording (check before use):")
        print(f"  Abstract: \"... a blind audit found {f['pct']:.0f}% of {f['n_decided']} decidable rule-violating annotations "
              f"to be labelling errors, compared with {c['pct']:.0f}% of {c['n_decided']} controls ...\"")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
