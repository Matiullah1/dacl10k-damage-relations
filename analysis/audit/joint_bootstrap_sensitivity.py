"""Sensitivity check for the audit intervals: photographs that hold polygons of both groups are resampled jointly.

The paper's photograph bootstrap (clustered_intervals.py, screening.py, host_comparator.py) resamples photographs
separately within each group, so the 7 photographs that contain both rule-violating and control polygons are drawn
independently in the two groups. Here every photograph is drawn once: photographs are stratified by whether they hold
decided polygons of the rule-violating group only, the control group only, or both, each stratum is resampled with
replacement to its own size, and all decided polygons of a drawn photograph enter in their own group. Group weights are
recomputed in every draw exactly as in the original estimators.

Usage:  python -I joint_bootstrap_sensitivity.py   (writes round2/joint_bootstrap_sensitivity.json)
"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parents[0] / "screening"))
import clustered_intervals as CI  # noqa: E402
import host_comparator as HC  # noqa: E402
from screening import BUDGETS, N_BOOT, TARGETS, inclusion  # noqa: E402

SEED = 0


def joint_photo_draws(photo_of, group_of, rng, n_boot):
    """photo_of, group_of: arrays over decided polygons. Yields index arrays of the drawn polygons."""
    photos = {}
    for i, (p, g) in enumerate(zip(photo_of, group_of)):
        photos.setdefault(p, {}).setdefault(g, []).append(i)
    strata = {}
    for p, gs in photos.items():
        strata.setdefault(tuple(sorted(gs)), []).append(np.concatenate([np.array(v) for v in gs.values()]))
    sizes = {k: len(v) for k, v in strata.items()}
    for _ in range(n_boot):
        pick = []
        for k, rows in strata.items():
            pick.extend(rows[j] for j in rng.integers(0, len(rows), len(rows)))
        yield np.concatenate(pick), sizes


def audit_rates(n, rng):
    """Error rates, difference, weighted prevalence and share of errors in the flagged group (2,000 polygons)."""
    key = {r["review_id"]: r for r in CI.csv.DictReader(open(HERE / "audit_key.csv", encoding="utf-8"))}
    photo, group, err = [], [], []
    for r in CI.csv.DictReader(open(HERE / "round2" / f"verdicts_reviewer{n}.csv", encoding="utf-8-sig")):
        if r["verdict"] == "unsure":
            continue
        k = key[r["review_id"]]
        photo.append(k["image"]); group.append(k["group"]); err.append(r["verdict"] in ("missing", "wrong"))
    group, err = np.array(group), np.array(err, float)
    f = group == "flagged"
    point = CI.stats(err[f].sum(), f.sum(), err[~f].sum(), (~f).sum())
    draws = {k: [] for k in point}
    strata = None
    for pick, strata in joint_photo_draws(photo, group, rng, N_BOOT):
        g, e = group[pick], err[pick]
        ff = g == "flagged"
        for k, v in CI.stats(e[ff].sum(), ff.sum(), e[~ff].sum(), (~ff).sum()).items():
            draws[k].append(v)
    return {"photo_strata": {"+".join(k): v for k, v in strata.items()},
            **{k: {"point": point[k], "ci": [float(np.percentile(draws[k], 2.5)), float(np.percentile(draws[k], 97.5))]}
               for k in point}}


def recovery(n, rng):
    """Estimated share of errors found (Eq. recovery) for the main review orders, 1,868 eligible polygons."""
    a = HC.load(HC.HERE / "annotation_host.csv", f"round2/verdicts_reviewer{n}.csv")
    groups = {"flagged": a["flagged"].to_numpy(), "not": ~a["flagged"].to_numpy()}
    N = {g: int(m.sum()) for g, m in groups.items()}
    dec = a["decided"].to_numpy()
    w = np.zeros(len(a))
    for g, m in groups.items():
        w[dec & m] = N[g] / (dec & m).sum()
    idx_dec = np.flatnonzero(dec)
    grp_dec = np.where(a["flagged"].to_numpy()[idx_dec], "flagged", "not")
    boot_w = np.zeros((N_BOOT, len(a)))
    strata = None
    for i, (pick, strata) in enumerate(joint_photo_draws(a["image"].to_numpy()[idx_dec], grp_dec, rng, N_BOOT)):
        rows = idx_dec[pick]
        for g, m in groups.items():
            sel = rows[m[rows]]
            np.add.at(boot_w[i], sel, N[g] / len(sel))
    od = HC.orders(a)
    main = HC.MAIN
    inc = {(m, b): inclusion(od[m], int(round(b * len(a)))) for m in main for b in BUDGETS}
    share = lambda ww, e, m, b: 100 * (inc[(m, b)] * ww * e).sum(-1) / (ww * e).sum(-1)
    res = {"photo_strata": {"+".join(k): v for k, v in strata.items()}, "errors_found": {}, "differences": {}}
    for target in TARGETS:
        e = a[target].to_numpy(float)
        for m in main:
            for b in (0.10, 0.20):
                res["errors_found"].setdefault(m, {})[f"{target}@{b}"] = {
                    "pct": float(share(w, e, m, b)),
                    "ci": [float(x) for x in np.percentile(share(boot_w, e, m, b), [2.5, 97.5])]}
        for m1, m2 in (("Rule (flagged first)", "Low model probability"), ("Host gap (model)", "Rule (flagged first)"),
                       ("Model combined", "Rule (flagged first)"), ("Rule, then model combined", "Rule (flagged first)")):
            for b in (0.10, 0.20):
                draws = share(boot_w, e, m1, b) - share(boot_w, e, m2, b)
                res["differences"][f"{target}: {m1} minus {m2} @ {b}"] = {
                    "points": float(share(w, e, m1, b) - share(w, e, m2, b)),
                    "ci": [float(x) for x in np.percentile(draws, [2.5, 97.5])]}
    return res


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    out = {"method": f"joint stratified photograph bootstrap, {N_BOOT} draws, seed {SEED}"}
    for n in (1, 2):
        rng = np.random.default_rng(SEED + n)
        out[f"reviewer{n}"] = {"audit": audit_rates(n, rng), "recovery": recovery(n, rng)}
    (HERE / "round2" / "joint_bootstrap_sensitivity.json").write_text(json.dumps(out, indent=2), encoding="utf-8")

    # side-by-side with the intervals used in the paper
    old_ci = json.loads((HERE / "round2" / "clustered_intervals.json").read_text(encoding="utf-8"))
    for n in (1, 2):
        old_hc = json.loads((HERE.parents[0] / "screening" / f"host_comparator_reviewer{n}.json").read_text(encoding="utf-8"))
        r = out[f"reviewer{n}"]
        print(f"=== reviewer {n}  (paper interval -> joint interval)   strata {r['audit']['photo_strata']}")
        for k in ("flagged_pct", "control_pct", "difference_points", "dataset_pct", "share_errors_in_flagged_pct"):
            o, j = old_ci[f"reviewer{n}"][k], r["audit"][k]
            print(f"  {k:30s} {j['point']:6.1f}   {o['ci'][0]:5.1f}-{o['ci'][1]:5.1f}  ->  {j['ci'][0]:5.1f}-{j['ci'][1]:5.1f}")
        for m, row in r["recovery"]["errors_found"].items():
            for t in ("err@0.1", "err@0.2"):
                o = old_hc["errors_found"].get(m, {}).get(t)
                j = row[t]
                os_ = f"{o['ci'][0]:5.1f}-{o['ci'][1]:5.1f}" if o else "    n/a    "
                print(f"  recovery {m:28s} {t:8s} {j['pct']:6.1f}   {os_}  ->  {j['ci'][0]:5.1f}-{j['ci'][1]:5.1f}")
        for k, j in r["recovery"]["differences"].items():
            if not k.startswith(("err:", "wrong:")):
                continue
            o = old_hc["differences"].get(k)
            os_ = f"{o['ci'][0]:6.1f} to {o['ci'][1]:6.1f}" if o else "       n/a       "
            print(f"  diff {k:62s} {j['points']:+6.1f}  {os_}  ->  {j['ci'][0]:6.1f} to {j['ci'][1]:6.1f}")


if __name__ == "__main__":
    main()
