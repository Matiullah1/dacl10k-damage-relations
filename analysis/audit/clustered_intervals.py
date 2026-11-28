"""Audit uncertainty that respects photographs: regions of one photo are not independent, so the Wilson intervals of
the paper (regions treated as independent) are compared with a bootstrap over photos.

Design: stratified cluster bootstrap. Within each group (rule-violating, control) the photos that contain decided
audited regions of that group are resampled with replacement, keeping all their regions together; the error rates,
their difference, the weighted estimate for all 2,000 exposed-reinforcement polygons (weights 397 : 1,603, as in the
paper) and the share of errors that lie in the rule-violating group are recomputed in each draw. The 7 photos with
regions of both groups are resampled independently in each group (the same approximation as the screening bootstrap).

Usage:  python -I clustered_intervals.py      (writes round2/clustered_intervals.json)
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
N_BOOT, SEED = 10000, 0
N_GROUP = {"flagged": 397, "control": 1603}   # all 2,000 exposed-reinforcement polygons of train + validation


def load(n):
    key = {r["review_id"]: r for r in csv.DictReader(open(HERE / "audit_key.csv", encoding="utf-8"))}
    out = {"flagged": {}, "control": {}}   # group -> photo -> list of error indicators (decided regions only)
    for r in csv.DictReader(open(HERE / "round2" / f"verdicts_reviewer{n}.csv", encoding="utf-8-sig")):
        if r["verdict"] == "unsure":
            continue
        k = key[r["review_id"]]
        out[k["group"]].setdefault(k["image"], []).append(r["verdict"] in ("missing", "wrong"))
    return out


VERDICTS = [("ok", "Labels correct"), ("missing", "A label is missing"), ("wrong", "Label is wrong"),
            ("unsure", "Cannot be decided")]


def load_all(n):
    """group -> list of photos -> list of verdicts of all reviewed regions (including undecided ones)."""
    key = {r["review_id"]: r for r in csv.DictReader(open(HERE / "audit_key.csv", encoding="utf-8"))}
    out = {"flagged": {}, "control": {}}
    for r in csv.DictReader(open(HERE / "round2" / f"verdicts_reviewer{n}.csv", encoding="utf-8-sig")):
        k = key[r["review_id"]]
        out[k["group"]].setdefault(k["image"], []).append(r["verdict"])
    return {g: list(d.values()) for g, d in out.items()}


def verdict_shares(n, rng):
    """Share of all reviewed regions per verdict and group, with intervals from the same photo bootstrap
    (separate random stream, so the error-rate intervals above are unchanged). A verdict that no region of a group
    received has no bootstrap interval."""
    res = {}
    for g, photos in load_all(n).items():
        counts = np.array([[sum(v == c for v in p) for c, _ in VERDICTS] for p in photos])   # photo x verdict
        totals = counts.sum(axis=1)
        point = 100 * counts.sum(axis=0) / totals.sum()
        draws = []
        for _ in range(N_BOOT):
            idx = rng.integers(0, len(photos), len(photos))
            draws.append(100 * counts[idx].sum(axis=0) / totals[idx].sum())
        draws = np.array(draws)
        res[g] = {c: {"point": float(point[i]), "regions": int(counts[:, i].sum()),
                      "ci": [float(np.percentile(draws[:, i], 2.5)), float(np.percentile(draws[:, i], 97.5))]
                      if counts[:, i].sum() else None} for i, (c, _) in enumerate(VERDICTS)}
    return res


def table_rows(res):
    """Rows of the audit table (main.tex, tab:audit) with photo-bootstrap intervals."""
    cell = lambda v: f"{v['point']:.1f} ({v['ci'][0]:.1f}--{v['ci'][1]:.1f})" if v["ci"] else f"{v['point']:.1f} (--)"
    lines = []
    for c, label in VERDICTS:
        lines.append(label + " & " + " & ".join(cell(res[f"reviewer{n}"]["verdicts"][g][c])
                                                for n in (1, 2) for g in ("flagged", "control")) + " \\\\")
    lines.append("\\midrule")
    lines.append("Annotation error, decided regions & " + " & ".join(
        cell(res[f"reviewer{n}"][f"{'flagged' if g == 'flagged' else 'control'}_pct"]) for n in (1, 2) for g in ("flagged", "control")) + " \\\\")
    return lines


def stats(err_f, n_f, err_c, n_c):
    p_f, p_c = err_f / n_f, err_c / n_c
    w_f, w_c = (N_GROUP[g] / sum(N_GROUP.values()) for g in ("flagged", "control"))
    est = w_f * p_f + w_c * p_c
    return {"flagged_pct": 100 * p_f, "control_pct": 100 * p_c, "difference_points": 100 * (p_f - p_c),
            "dataset_pct": 100 * est, "share_errors_in_flagged_pct": 100 * w_f * p_f / est}


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    rng = np.random.default_rng(SEED)
    res = {"method": f"stratified bootstrap over photographs, {N_BOOT} draws, seed {SEED}"}
    for n in (1, 2):
        data = load(n)
        arr = {g: (np.array([sum(v) for v in d.values()]), np.array([len(v) for v in d.values()])) for g, d in data.items()}
        point = stats(arr["flagged"][0].sum(), arr["flagged"][1].sum(), arr["control"][0].sum(), arr["control"][1].sum())
        draws = {k: [] for k in point}
        for _ in range(N_BOOT):
            s = {}
            for g, (e, m) in arr.items():
                idx = rng.integers(0, len(e), len(e))
                s[g] = (e[idx].sum(), m[idx].sum())
            for k, v in stats(*s["flagged"], *s["control"]).items():
                draws[k].append(v)
        res[f"reviewer{n}"] = {
            "photos": {g: len(d) for g, d in data.items()},
            "decided_regions": {g: int(arr[g][1].sum()) for g in arr},
            **{k: {"point": point[k], "ci": [float(np.percentile(draws[k], 2.5)), float(np.percentile(draws[k], 97.5))]} for k in point}}
        r = res[f"reviewer{n}"]
        print(f"reviewer {n}: photos {r['photos']}, decided regions {r['decided_regions']}")
        for k in point:
            print(f"   {k:30s} {r[k]['point']:6.1f}  (95% CI {r[k]['ci'][0]:.1f}--{r[k]['ci'][1]:.1f})")
    rng_v = np.random.default_rng(SEED + 1)
    for n in (1, 2):
        res[f"reviewer{n}"]["verdicts"] = verdict_shares(n, rng_v)
    (HERE / "round2" / "clustered_intervals.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    rows = table_rows(res)
    (HERE.parents[1] / "paper" / "tables" / "tab_audit_clustered.tex").write_text("\n".join(rows) + "\n", encoding="utf-8")
    print("\n".join(rows))


if __name__ == "__main__":
    main()
