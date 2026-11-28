"""Annotation audit: checks and results for the reviewers' exports (round2/package/audit2_verdicts_reviewerN.csv).

  * Checks: completeness, notes for verdicts 2-4, review times, and signs of dependence between reviewers
    (identical notes, identical note wording including capitalisation, timing).
  * Results per reviewer: error rates of rule-violating annotations and controls among decided cards (Wilson
    intervals, Fisher's exact test), the estimated share of erroneous exposed-rebar annotations in the labelled
    training and validation splits, error types from the notes, fixed notes (erosion, thin cover, rust-only bar,
    "labelled as").
  * Agreement: Cohen's kappa on the four verdicts and on error vs no error.
  * Writes round2/verdicts_reviewerN.csv with the review ids of audit_key.csv (review_id, verdict, note), so the
    statistics and screening scripts can be run on these verdicts, and round2/round2_results.json.

Usage:  python round2_analysis.py [--reviewers 1 2]   (run from analysis/audit)
"""
import argparse
import csv
import json
import re
import sys
from collections import Counter
from datetime import datetime
from pathlib import Path

from scipy.stats import fisher_exact

from analyze_audit import wilson, kappa, fmt

HERE = Path(__file__).resolve().parent
R2 = HERE / "round2"
ERR = ("missing", "wrong")
CATS = ["ok", "missing", "wrong", "unsure"]
N_FLAGGED, N_TOTAL = 397, 2000


# Reviewers' clarification (2026-10-26): on card A194 both reviewers' "missing" verdicts concern a rust label drawn on
# freshly exposed bars without visible rust (a wrongly present neighbouring label), not missing rust. Verdicts and notes
# stay as recorded; only the error type used for the error-type table is reclassified.
NOTE_TYPE_OVERRIDES = {"A194": {"rust label on unrusted bar"}}


# Verdict for card A220 updated after re-inspection by both reviewers: tendon cladding tube, labels correct
# (dacl10k definition of Exposed Rebars).
VERDICT_OVERRIDES = {"A220": ("ok", "tendon cladding tube")}


def card_types(card, verdict, note):
    return NOTE_TYPE_OVERRIDES.get(card) or note_types(verdict, note)


def note_types(verdict, note):
    n = note.lower()
    out = set()
    if verdict == "missing":
        for t, pat in (("missing spalling", r"spall"), ("missing rust", r"rust(?!-only)"), ("missing rock pocket", r"rock"),
                       ("missing cavity", r"cavit"), ("hollow", r"hollow")):
            if re.search(pat, n):
                out.add(t)
        if not out:
            out.add("missing (unspecified)")
        if re.search(r"labell?ed as erosion", n):
            out.add("rock pocket as erosion" if "rock" in n else "spalling as erosion")
    if verdict == "wrong":
        out.add("wrong: steel element" if re.search(r"plate|angle|pipe|steel|joint", n) else
                "wrong: nail / tie / fixer" if re.search(r"nail|tie|wire|fixer|anchor|bolt", n) else
                "wrong: other" if "thin cover" in n else
                "wrong: rust stain" if re.search(r"stain|rust", n) else
                "wrong: concrete or paint" if re.search(r"concrete|paint", n) else "wrong: other")
    if verdict == "ok" and "thin cover" in n:
        out.add("note: thin cover")
    for t, pat in (("note: erosion", r"(?<!as )erosion"), ("note: rust-only bar", r"rust-only"),
                   ("note: labelled as erosion", r"labell?ed as erosion")):
        if re.search(pat, n):
            out.add(t)
    return out


TYPE_ROWS = [("missing spalling", "Label missing: spalling"), ("spalling as erosion", "\\quad of which annotated as erosion"),
             ("missing rock pocket", "Label missing: rock pocket"), ("rock pocket as erosion", "\\quad of which annotated as erosion"),
             ("missing rust", "Label missing: rust"),
             ("wrong: rust stain", "Label wrong: rust stain"),
             ("wrong: steel element", "Label wrong: steel element (plate, angle, pipe, joint)"),
             ("wrong: nail / tie / fixer", "Label wrong: nail, tie wire or fixer"),
             ("wrong: concrete or paint", "Label wrong: concrete or paint"), ("wrong: other", "Label wrong: other or unspecified"),
             (None, None),
             ("note: thin cover", "Judged correct, note \\emph{thin cover}")]
VERDICT_ROWS = [("ok", "Labels correct"), ("missing", "A label is missing"), ("wrong", "Label is wrong"), ("unsure", "Cannot be decided")]


def write_tables(v, key2, res, tables_out):
    """Paper tables for two reviewers: verdict shares, error types, agreement matrix, label screening."""
    groups = {g: [c for c in key2 if key2[c]["group"] == g] for g in ("flagged", "control")}
    n1, n2 = list(v)[:2]
    lines = []
    for verdict, label in VERDICT_ROWS:
        cells = []
        for n in (n1, n2):
            for g in ("flagged", "control"):
                k = sum(v[n][c]["verdict"] == verdict for c in groups[g])
                cells.append(fmt(*wilson(k, len(groups[g]))))
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    lines.append("\\midrule")
    cells = [fmt(res["reviewers"][n][g]["pct"], *res["reviewers"][n][g]["ci"]) for n in (n1, n2) for g in ("flagged", "control")]
    lines.append("Annotation error, decided regions$^{a}$ & " + " & ".join(cells) + " \\\\")
    Path(tables_out, "tab_audit.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    lines = []
    for key, label in TYPE_ROWS:
        if key is None:
            lines.append("\\midrule")
            continue
        cells = []
        for n in (n1, n2):
            for g in ("flagged", "control"):
                k = sum(key in card_types(c, v[n][c]["verdict"], v[n][c]["note"]) for c in groups[g])
                cells.append(f"{k} ({100 * k / len(groups[g]):.1f})")
        lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
    Path(tables_out, "tab_audit_types.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    conf = res["agreement"]["confusion"]
    lines = [f"{label} & " + " & ".join(str(conf[p][q]) for q, _ in VERDICT_ROWS) + " \\\\" for p, label in VERDICT_ROWS]
    Path(tables_out, "tab_agreement.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")

    scr = {n: R2 / f"screening_reviewer{n}.json" for n in (n1, n2)}
    if all(p.exists() for p in scr.values()):
        found = {n: json.loads(p.read_text(encoding="utf-8"))["annotations"]["errors_found"] for n, p in scr.items()}
        methods = [("Rule (flagged first)", "Rule-violating first"), ("Low model probability", "Lowest model probability first"),
                   ("Rule, then low model probability", "Rule-violating first, then lowest probability")]
        blocks = [("err", "All annotation errors"), ("wrong", "Labels that are not reinforcement"),
                  ("missing", "Reinforcement with a missing neighbouring label")]
        lines = []
        for target, title in blocks:
            if lines:
                lines.append("\\midrule")
            lines.append(f"\\multicolumn{{5}}{{l}}{{\\emph{{{title}}}}} \\\\")
            for m, label in methods:
                cells = []
                for n in (n1, n2):
                    for b in ("0.1", "0.2"):
                        x = found[n][m][f"{target}@{b}"]
                        cells.append(f"{x['pct']:.1f} ({x['ci'][0]:.1f}--{x['ci'][1]:.1f})")
                lines.append(f"{label} & " + " & ".join(cells) + " \\\\")
        Path(tables_out, "tab_screening_labels.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    else:
        print("(label-screening table skipped: run screening.py with --results round2/screening_reviewerN.json first)")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    ap.add_argument("--reviewers", nargs="+", type=int, default=[1, 2])
    ap.add_argument("--tables-out", default=str(HERE.parents[1] / "paper" / "tables"))
    a = ap.parse_args()
    key2 = {r["card_id"]: r for r in csv.DictReader(open(R2 / "audit2_key.csv", encoding="utf-8"))}
    key1 = {r["review_id"]: r for r in csv.DictReader(open(HERE / "audit_key.csv", encoding="utf-8"))}
    v = {n: {r["card_id"]: r for r in csv.DictReader(open(R2 / "package" / f"audit2_verdicts_reviewer{n}.csv", newline="", encoding="utf-8-sig"))}
         for n in a.reviewers}
    for rows in v.values():
        for card, (verdict, note) in VERDICT_OVERRIDES.items():
            rows[card] = {**rows[card], "verdict": verdict, "note": note}
    res = {"checks": {}, "reviewers": {}, "agreement": {}}

    print("=== checks")
    for n, rows in v.items():
        dec = [r for r in rows.values() if r["verdict"]]
        no_note = [c for c, r in rows.items() if r["verdict"] in ("missing", "wrong", "unsure") and not r["note"].strip()]
        res["checks"][n] = {"cards": len(rows), "with_verdict": len(dec), "missing_note": no_note}
        print(f"  reviewer {n}: {len(dec)}/{len(rows)} verdicts, {len(no_note)} verdicts 2-4 without note", end="")
        # review timing, only when the export still has its reviewed_at column (the public copy omits it)
        times = sorted(datetime.fromisoformat(r["reviewed_at"].replace("Z", "+00:00")) for r in dec if r.get("reviewed_at"))
        if times:
            gaps = [(b - c).total_seconds() for c, b in zip(times, times[1:])]
            work = sum(g for g in gaps if g < 600)  # pauses over 10 min are breaks
            med = sorted(gaps)[len(gaps) // 2] if gaps else float("nan")
            res["checks"][n].update({"first": str(times[0]), "last": str(times[-1]), "active_minutes": work / 60,
                                     "median_seconds_per_card": med})
            print(f"; {times[0]:%Y-%m-%d %H:%M} to {times[-1]:%Y-%m-%d %H:%M} UTC, about {work / 60:.0f} active minutes, "
                  f"median {med:.0f} s per card", end="")
        print()
    if len(v) >= 2:
        n1, n2 = a.reviewers[:2]
        ids = sorted(v[n1])
        same_v = sum(v[n1][i]["verdict"] == v[n2][i]["verdict"] for i in ids)
        both_note = [i for i in ids if v[n1][i]["note"].strip() and v[n2][i]["note"].strip()]
        same_note = [i for i in both_note if v[n1][i]["note"].strip() == v[n2][i]["note"].strip()]
        same_note_ci = [i for i in both_note if v[n1][i]["note"].strip().lower() == v[n2][i]["note"].strip().lower()]
        chips = {"spalling", "rust", "rock pocket", "cavity", "hollow", "rust stain", "nail / tie wire", "concrete", "erosion",
                 "thin cover", "rust-only bar", "blurry", "too small"}
        free = [i for i in same_note if any(p.strip() not in chips for p in v[n1][i]["note"].split(";"))]
        res["checks"]["pair"] = {"identical_verdicts": same_v, "both_noted": len(both_note), "identical_notes": len(same_note),
                                 "identical_notes_ignoring_case": len(same_note_ci), "identical_free_text_notes": len(free)}
        has_ts = all(v[n][i].get("reviewed_at") for n in (n1, n2) for i in ids)
        if has_ts:
            res["checks"]["pair"]["identical_timestamps"] = sum(v[n1][i]["reviewed_at"] == v[n2][i]["reviewed_at"] for i in ids)
        res["checks"]["pair"]["examples_free_text"] = [(i, v[n1][i]["note"]) for i in free[:15]]
        print(f"  pair: identical verdicts {same_v}/{len(ids)}; both wrote a note on {len(both_note)} cards, identical note "
              f"{len(same_note)} (ignoring case {len(same_note_ci)}), of which with free text beyond the note buttons {len(free)}"
              + (f"; identical timestamps {res['checks']['pair']['identical_timestamps']}" if has_ts else ""))
        for i, t in res["checks"]["pair"]["examples_free_text"]:
            print(f"     {i}: '{t}'")

    print("\n=== results per reviewer (sample design: 397 rule-violating, 100 controls)")
    for n, rows in v.items():
        cols = ["review_id", "verdict", "note"] + (["reviewed_at"] if all("reviewed_at" in r for r in rows.values()) else [])
        mapped = [{"review_id": key2[c]["review_id"], "verdict": r["verdict"], "note": r["note"],
                   **({"reviewed_at": r["reviewed_at"]} if "reviewed_at" in cols else {})} for c, r in rows.items()]
        with open(R2 / f"verdicts_reviewer{n}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=cols)
            w.writeheader()
            w.writerows(sorted(mapped, key=lambda x: x["review_id"]))
        rr = {}
        for g in ("flagged", "control"):
            ids = [c for c in rows if key2[c]["group"] == g]
            dec = [c for c in ids if rows[c]["verdict"] != "unsure"]
            k = sum(rows[c]["verdict"] in ERR for c in dec)
            p, lo, hi = wilson(k, len(dec))
            rr[g] = {"k": k, "n": len(dec), "unsure": len(ids) - len(dec), "pct": p, "ci": [lo, hi],
                     "wrong": sum(rows[c]["verdict"] == "wrong" for c in dec), "missing": sum(rows[c]["verdict"] == "missing" for c in dec)}
        f_, c_ = rr["flagged"], rr["control"]
        pval = fisher_exact([[f_["k"], f_["n"] - f_["k"]], [c_["k"], c_["n"] - c_["k"]]])[1]
        w1, w2 = N_FLAGGED / N_TOTAL, 1 - N_FLAGGED / N_TOTAL
        est = w1 * f_["k"] / f_["n"] + w2 * c_["k"] / c_["n"]
        est_wrong = w1 * f_["wrong"] / f_["n"] + w2 * c_["wrong"] / c_["n"]
        types = {g: Counter(t for c in rows if key2[c]["group"] == g for t in card_types(c, rows[c]["verdict"], rows[c]["note"]))
                 for g in ("flagged", "control")}
        by_rule = {}
        for name, cond in (("host rule only", lambda k: k["flag_no_host"] == "True" and k["flag_no_rust"] == "False"),
                           ("rust rule only", lambda k: k["flag_no_host"] == "False" and k["flag_no_rust"] == "True"),
                           ("both rules", lambda k: k["flag_no_host"] == "True" and k["flag_no_rust"] == "True")):
            ids = [c for c in rows if key2[c]["group"] == "flagged" and cond(key1[key2[c]["review_id"]]) and rows[c]["verdict"] != "unsure"]
            by_rule[name] = [sum(rows[c]["verdict"] in ERR for c in ids), len(ids)]
        rr.update({"fisher_p": pval, "ratio": (f_["k"] / f_["n"]) / (c_["k"] / c_["n"]) if c_["k"] else None,
                   "dataset_estimate": 100 * est, "dataset_estimate_wrong": 100 * est_wrong, "share_errors_in_flagged": 100 * w1 * f_["k"] / f_["n"] / est,
                   "types": {g: dict(t) for g, t in types.items()}, "by_rule": by_rule})
        res["reviewers"][n] = rr
        print(f"  reviewer {n}: rule-violating {fmt(f_['pct'], *f_['ci'])}% ({f_['k']}/{f_['n']}, {f_['unsure']} undecided)   "
              f"controls {fmt(c_['pct'], *c_['ci'])}% ({c_['k']}/{c_['n']})   Fisher p = {pval:.2g}; dataset estimate "
              f"{100 * est:.1f}% (not reinforcement {100 * est_wrong:.1f}%); {rr['share_errors_in_flagged']:.0f}% of errors in the flagged fifth")
        print(f"    by rule: " + ", ".join(f"{k} {a_}/{b_}" for k, (a_, b_) in by_rule.items()))
        for g in ("flagged", "control"):
            print(f"    {g:<8} " + ", ".join(f"{t} {c}" for t, c in sorted(types[g].items())))

    if len(v) >= 2:
        n1, n2 = a.reviewers[:2]
        ids = sorted(v[n1])
        x, y = [v[n1][i]["verdict"] for i in ids], [v[n2][i]["verdict"] for i in ids]
        both = [(p, q) for p, q in zip(x, y) if "unsure" not in (p, q)]
        xb, yb = ["e" if p in ERR else "o" for p, _ in both], ["e" if q in ERR else "o" for _, q in both]
        res["agreement"] = {"percent": 100 * sum(p == q for p, q in zip(x, y)) / len(ids), "kappa4": kappa(x, y, CATS),
                            "n_both_decided": len(both), "percent_binary": 100 * sum(p == q for p, q in zip(xb, yb)) / len(both),
                            "kappa_binary": kappa(xb, yb, ["e", "o"]),
                            "confusion": {p: {q: sum(a1 == p and b1 == q for a1, b1 in zip(x, y)) for q in CATS} for p in CATS}}
        ag = res["agreement"]
        print(f"\n=== agreement reviewer {n1} vs {n2}: identical verdicts {ag['percent']:.1f}%, kappa {ag['kappa4']:.2f}; "
              f"error vs no error {ag['percent_binary']:.1f}% of {len(both)} cards both decided, kappa {ag['kappa_binary']:.2f}")
        print("  rows reviewer %d, columns reviewer %d: %s" % (n1, n2, CATS))
        for p in CATS:
            print(f"  {p:<8}" + "".join(f"{ag['confusion'][p][q]:>8}" for q in CATS))
    if len(v) >= 2:
        write_tables(v, key2, res, a.tables_out)
    (R2 / "round2_results.json").write_text(json.dumps(res, indent=2, default=str), encoding="utf-8")
    print(f"\nwrote {R2 / 'round2_results.json'}, round2/verdicts_reviewerN.csv and the paper tables in {a.tables_out}")


if __name__ == "__main__":
    main()
