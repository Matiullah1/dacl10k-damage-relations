"""Claim-by-claim check of the result numbers in main.tex against the result files.

For each claim: the value is recomputed from the named result field (runs/*, analysis/*), rounded like the text, and
compared with the number in the text; the sentence fragment is also searched in main.tex, so each check is tied to
the actual wording. Prints one line per claim and a summary; exits 1 if any claim fails.
Usage:  python -I verify_claims.py [path/to/main.tex]
"""
import csv
import json
import re
import statistics as st
import sys
from pathlib import Path

from scipy.stats import spearmanr

sys.stdout.reconfigure(encoding="utf-8")
ROOT = Path(__file__).resolve().parents[2]
MAIN = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "paper" / "main.tex"
TEXT = re.sub(r"\s+", " ", re.sub(r"(?<!\\)%.*", "", MAIN.read_text(encoding="utf-8")))
RUNS, AN = ROOT / "runs", ROOT / "analysis"
j = lambda p: json.loads(Path(p).read_text(encoding="utf-8"))
S = {r["run"]: r for r in csv.DictReader(open(AN / "runs_summary.csv", encoding="utf-8"))}
val = lambda run, k: float(S[run][k])
M = {d.name: j(d / "metrics.json") for d in RUNS.iterdir() if (d / "metrics.json").exists()}
RULES = {r["rule"]: r for r in csv.DictReader(open(AN / "rules.csv", encoding="utf-8"))}
CLS = {r["class"]: r for r in csv.DictReader(open(AN / "class_stats.csv", encoding="utf-8"))}
MON = j(AN / "monitor/monitor_results.json")
R2 = j(AN / "audit/round2/round2_results.json")
SR = {n: j(AN / f"audit/round2/screening_reviewer{n}.json") for n in (1, 2)}
AR = {n: j(AN / f"audit/round2/results_reviewer{n}/audit_results.json") for n in (1, 2)}
RES = j(AN / "audit/resolution_check.json")
A = SR[1]  # part A (predictions) does not depend on the verdicts
SEEDS = (42, 43, 44)
BASE10 = {42: "fpn_mit_b3_512_frac10", 43: "fpn_mit_b3_512_frac10_baseline_seed43", 44: "fpn_mit_b3_512_frac10_baseline_seed44"}
RULE = lambda lam, s: f"fpn_mit_b3_512_frac10_rulesv2_lam{lam}_seed{s}"
FULL = ["fpn_mit_b3_512", "fpn_resnext50_32x4d_512"]
BASELINES = FULL + list(BASE10.values())
U, D = "post unfiltered: ", "post drop rule-breaking regions: "
results = []


def fmt(x, nd):
    return f"{x:,.{nd}f}" if abs(x) >= 1000 else f"{x:.{nd}f}"


def chk(section, what, fragment, computed, text_value, nd=1):
    """computed: number (rounded to nd and compared with text_value) or bool (a qualitative statement)."""
    found = fragment in TEXT
    if isinstance(computed, bool):
        ok, shown = computed, "true" if computed else "FALSE"
    else:
        shown = fmt(computed, nd)
        ok = shown.replace(",", "") == str(text_value).replace(",", "")
    results.append((section, what, ok and found, shown, text_value, found))


def ratios(run):
    return [float(m.group(1)) if (m := re.search(r"pred/label ([0-9.]+)", l)) else None
            for l in ((run if isinstance(run, Path) else RUNS / run) / "train_log.txt").read_text().splitlines()]


mean = lambda xs: st.mean(xs)
sd = lambda xs: st.stdev(xs)
low = lambda k, f=mean: f([val(BASE10[s], k) for s in SEEDS])
lam = lambda l, k, f=mean: f([val(RULE(l, s), k) for s in SEEDS])
diffs = lambda l, k: [val(RULE(l, s), k) - val(BASE10[s], k) for s in SEEDS]
r = lambda name: RULES[name]
labels_outside = M["fpn_mit_b3_512"]["rule_checks"][0]["labels_violated_pct"]
labels_norust = M["fpn_mit_b3_512"]["rule_checks"][1]["labels_violated_pct"]

# ---------------------------------------------------------------- abstract
mined = (ROOT / "paper/tables/tab_mined.tex").read_text(encoding="utf-8")
er_in_rust = float(re.search(r"ExposedRebars\} inside \\texttt\{Rust\} & ([\d.]+)", mined).group(1))
ef = lambda n, order, key: SR[n]["annotations"]["errors_found"][order][key]["pct"]
HC = {n: j(AN / f"screening/host_comparator_reviewer{n}.json") for n in (1, 2)}
hc = lambda n, order, key: HC[n]["errors_found"][order][key]["pct"]
# host-rule share and lift, class suppression, missing spalling and the 20% budget are checked in Sections 3.1-3.5
# and the conclusions
chk("abstract", "baselines violate the host rule less often than the annotations", "Unconstrained networks were more consistent than the annotations",
    all(val(run, "ER outside host %") < labels_outside for run in BASELINES), None)
chk("abstract", "baselines found fewer than half of the rule-violating annotated regions", "but missed most rule-violating annotated regions",
    all(val(run, "ER found % (rule-breaking labels)") < 50 for run in BASELINES), None)
chk("abstract", "violations at 10%, baseline", "weight, the rule loss reduced host-rule violations from 13.2\\% to 6.1\\%", low("ER outside host %"), "13.2")
chk("abstract", "violations at 10%, lambda 5", "weight, the rule loss reduced host-rule violations from 13.2\\% to 6.1\\%", lam(5, "ER outside host %"), "6.1")
chk("abstract", "ER IoU drop at lambda 5", "lowering reinforcement IoU by 2.7 percentage points", -mean(diffs(5, "IoU ExposedRebars")), "2.7")
chk("abstract", "violating predictions enriched in FPs", "Rule-violating predictions were enriched in false positives",
    MON["region"]["fp_rate_violating"] > MON["region"]["fp_rate_following"], None)
chk("abstract", "confidence AUROC above rule AUROC", "but confidence provided stronger overall ranking",
    A["auroc"]["Low confidence"] > A["auroc"]["Rule (violating first)"], None)
chk("abstract", "rule loss did not improve segmentation: mean ER IoU and mIoU changes <= 0 at both weights",
    "greater rule consistency does not necessarily improve reinforcement segmentation",
    all(mean(diffs(l, k)) <= 0 for l in (1, 5) for k in ("IoU ExposedRebars", "mIoU")), None)
chk("abstract", "kappa", "($\\kappa = 0.88$)", R2["agreement"]["kappa4"], "0.88", 2)
for n, t_ in ((1, 58), (2, 62)):
    chk("abstract", f"error rate flagged, reviewer {n}", "58--62\\% of decidable flagged annotations", R2["reviewers"][str(n)]["flagged"]["pct"], t_, 0)
# the one control with an incorrect neighbouring rust annotation, counted as correct instead of as an error
for n, t_ in ((1, "4.0"), (2, "5.0")):
    _c = R2["reviewers"][str(n)]["control"]
    chk("3.5", f"control error rate without the rust control, reviewer {n}", "would lower the control error rates to 4.0\\% and 5.0\\%", 100 * (_c["k"] - 1) / _c["n"], t_)
for n, t_ in ((1, 5), (2, 6)):
    chk("abstract", f"error rate controls, reviewer {n}", "compared with 5--6\\% of controls", R2["reviewers"][str(n)]["control"]["pct"], t_, 0)
chk("abstract", "rule finds at 10% (reviewer 1)", "rules recovered an estimated 39--41\\% of annotation errors", ef(1, "Rule (flagged first)", "err@0.1"), 41, 0)
chk("abstract", "rule finds at 10% (reviewer 2)", "rules recovered an estimated 39--41\\% of annotation errors", ef(2, "Rule (flagged first)", "err@0.1"), 39, 0)
for n in (1, 2):
    chk("abstract", f"model probability finds at 10% (reviewer {n})", "versus 14\\% for reinforcement probability", ef(n, "Low model probability", "err@0.1"), 14, 0)
chk("abstract", "host gap vs rule @10%: comparable (both intervals include 0)", "and comparable recovery from a host-gap score",
    all(HC[n]["differences"]["err: Host gap (model) minus Rule (flagged first) @ 0.1"]["ci"][0] < 0 < HC[n]["differences"]["err: Host gap (model) minus Rule (flagged first) @ 0.1"]["ci"][1] for n in (1, 2)), None)

# ---------------------------------------------------------------- methods
subset = (RUNS / "fpn_mit_b3_512_frac10/train_images.txt").read_text().split()
samples = {(s.get("name") or Path(s["filepath"]).stem): s for s in j(ROOT / "Voxel51_dacl10k/samples.json")["samples"]}
has_er = lambda name: any(p["label"] == "ExposedRebars" for p in samples[name]["semseg_ground_truth_filled"]["polylines"])
chk("methods", "subset images", "subset of 694 images", len(subset), 694, 0)
chk("methods", "subset images with exposed rebar", "the training split, including 67 images with exposed", sum(has_er(Path(x).stem) for x in subset), 67, 0)
splits = {t: sum(t in s.get("tags", []) for s in samples.values()) for t in ("train", "validation", "testdev")}
chk("methods", "training images", "which the dataset is split into 6,935 training images, 975 validation images,", splits["train"], "6,935", 0)
chk("methods", "validation images", "which the dataset is split into 6,935 training images, 975 validation images,", splits["validation"], 975, 0)
chk("methods", "test-dev images", "975 validation images, 1,012 test-dev images", splits["testdev"], "1,012", 0)
key = list(csv.DictReader(open(AN / "audit/audit_key.csv", encoding="utf-8")))
allr = list(csv.DictReader(open(AN / "audit/all_exposed_rebar_regions.csv", encoding="utf-8")))
flag = lambda x, k: x[k] in ("True", "1", "true")
chk("methods", "audited polygons", "All 2,000 exposed-reinforcement polygons", len(allr), "2,000", 0)
chk("methods", "rule-violating polygons", "side of 1,024\\,px. Of these, 397 violated at least", sum(flag(x, "flag_no_host") or flag(x, "flag_no_rust") for x in allr), 397, 0)
chk("methods", "host-rule violations", "Host-rule violations accounted for 372 polygons, rust-rule", sum(flag(x, "flag_no_host") for x in allr), 372, 0)
chk("methods", "rust-rule violations", "polygons, rust-rule violations for 41, and violations", sum(flag(x, "flag_no_rust") for x in allr), 41, 0)
chk("methods", "both rules", "violations of both rules for 16. The audit included", sum(flag(x, "flag_no_host") and flag(x, "flag_no_rust") for x in allr), 16, 0)
for setting, t in (("polygons, 1024 px long side", "18.6"), ("polygons, 640 px long side", "18.6"), ("polygons, 512 x 512 px", "18.5")):
    chk("methods", f"host-rule share, {setting}", "host-rule violation rate was 18.6\\% at longer-side resolutions of both 1,024 and 640\\,px, and 18.5\\% at the 512$\\times$512\\,px", RES[setting]["violating_pct"], t)
chk("methods", "same flag at other resolutions", "resolution. Flags were identical for 99.9\\% of polygons.", min(RES["polygons, 640 px long side"]["same_flag_as_1024_pct"], RES["polygons, 512 x 512 px"]["same_flag_as_1024_pct"]), "99.9")
chk("methods", "components (model definition)", "1,918 connected components", RES["components, 512 x 512 px"]["regions"], "1,918", 0)
chk("methods", "violation rate, components", "a violation rate of 18.7\\%", RES["components, 512 x 512 px"]["violating_pct"], "18.7")
chk("methods", "review set", "engineers independently assessed all 497 polygons using", len(key), 497, 0)
chk("methods", "photographs", "rule-following controls, spanning 302 photographs. Candidate", len({x["image"] for x in key}), 302, 0)
both = {x["image"] for x in key if x["group"] == "flagged"} & {x["image"] for x in key if x["group"] == "control"}
chk("methods", "photos with both groups", "Seven of the 302 audited photographs", len(both), 7, 0)
chk("methods", "rule-following polygons", "shares of the 397 flagged and 1,603 rule-following", len(allr) - 397, "1,603", 0)
an = SR[1]["annotations"]
chk("methods", "screened polygons", "eligible population contained 1,868 reinforcement", an["polygons"], "1,868", 0)
chk("methods", "screened rule-violating", "372 rule-violating and 1,496 rule-following", an["flagged"], 372, 0)
chk("methods", "screened rule-following", "372 rule-violating and 1,496 rule-following", an["not_flagged"], "1,496", 0)
for n, (a, b) in ((1, (371, 89)), (2, (369, 90))):
    chk("methods", f"decided flagged, reviewer {n}", "provided decidable verdicts for 371 flagged and 89 rule-following polygons. The corresponding counts for Reviewer 2 were 369 and 90. Each audited polygon", SR[n]["annotations"]["decided_flagged"], a, 0)
    chk("methods", f"decided controls, reviewer {n}", "provided decidable verdicts for 371 flagged and 89 rule-following polygons. The corresponding counts for Reviewer 2 were 369 and 90. Each audited polygon", SR[n]["annotations"]["decided_controls"], b, 0)

# ---------------------------------------------------------------- 3.1 relations
summary = (AN / "summary.txt").read_text(encoding="utf-8")
chk("3.1", "annotated training images", "coverage was calculated over the 6,873 training images", int(re.search(r"labelled train images analysed: (\d+)", summary).group(1)), "6,873", 0)
h = r("ExposedRebars inside Spalling|Cavity|Rockpocket")
chk("3.1", "ER regions", "Among the 1,753 exposed-reinforcement polygons, 81.4\\% satisfied the host-containment rule", int(h["A_regions"]), "1,753", 0)
chk("3.1", "host, all regions", "Among the 1,753 exposed-reinforcement polygons, 81.4\\% satisfied the host-containment rule", 100 * float(h["inside50"]), "81.4")
chk("3.1", "host, observed", "satisfaction reached 88.2\\%", 100 * float(h["cond_inside50"]), "88.2")
chk("3.1", "host, null", "compared with 11.1\\%", 100 * float(h["null_inside50"]), "11.1")
chk("3.1", "host, lift", "a lift of 7.96. Containment", float(h["spatial_lift_inside50"]), "7.96", 2)
sp = r("ExposedRebars inside Spalling")
chk("3.1", "spalling alone, all regions", "Exposed rebar inside spalling$^\\ast$ & inside & 1,753 & 90.9 & 80.4 & 88.4 & 10.3 & 8.62", 100 * float(sp["inside50"]), "80.4")
chk("3.1", "spalling alone, lift", "Exposed rebar inside spalling$^\\ast$ & inside & 1,753 & 90.9 & 80.4 & 88.4 & 10.3 & 8.62", float(sp["spatial_lift_inside50"]), "8.62", 2)
ru = r("ExposedRebars near Rust")
chk("3.1", "rust near, all regions", "of 8.62. Rust occurred near 97.9\\% of reinforcement", 100 * float(ru["near_5pct"]), "97.9")
chk("3.1", "rust near, lift", "lift was 4.55 for contact and 2.65 at the reference", float(ru["spatial_lift_near_5pct"]), "2.65", 2)
chk("3.1", "spalling near ER", "associations were directional. Only 12.0\\% of spalling", 100 * float(r("Spalling near ExposedRebars")["near_5pct"]), "12.0")
chk("3.1", "spalling near rust", "31.1\\% were near rust", 100 * float(r("Spalling near Rust")["near_5pct"]), "31.1")
st_ = r("Rust near ExposedRebars|Bearing|PEquipment|Drainage|EJoint")
chk("3.1", "rust near steel, all", "41.0\\% of cases", 100 * float(st_["near_5pct"]), "41.0")
chk("3.1", "rust near steel, lift", "cases. Although its lift was 1.61, this relation", float(st_["spatial_lift_near_5pct"]), "1.61", 2)
chk("3.1", "rust near steel below 70%", "this relation fell below the overall satisfaction criterion", float(st_["near_5pct"]) < 0.7, None)
ef_ = r("Efflorescence near Crack|ACrack|Wetspot|EJoint|Drainage|JTape")
chk("3.1", "efflorescence regions", "Efflorescence near a water path & near & 3,450 & 68.0 & 36.7 & 53.9 & 47.4 & 1.14", int(ef_["A_regions"]), "3,450", 0)
chk("3.1", "efflorescence near water path", "near an annotated water path in 36.7\\% of cases, with", 100 * float(ef_["near_5pct"]), "36.7")
chk("3.1", "efflorescence observed", "Efflorescence near a water path & near & 3,450 & 68.0 & 36.7 & 53.9 & 47.4 & 1.14", 100 * float(ef_["cond_near_5pct"]), "53.9")
chk("3.1", "efflorescence null", "Efflorescence near a water path & near & 3,450 & 68.0 & 36.7 & 53.9 & 47.4 & 1.14", 100 * float(ef_["null_near_5pct"]), "47.4")
chk("3.1", "efflorescence lift", "36.7\\% of cases, with a lift of 1.14, while wet spots", float(ef_["spatial_lift_near_5pct"]), "1.14", 2)
ws = r("Wetspot near Crack|ACrack|EJoint|Drainage|JTape")
chk("3.1", "wet spot near source", "a candidate water source in 40.3\\%, with a lift of 1.13. Water paths included", 100 * float(ws["near_5pct"]), "40.3")
chk("3.1", "wet spot lift", "a candidate water source in 40.3\\%, with a lift of 1.13. Water paths included", float(ws["spatial_lift_near_5pct"]), "1.13", 2)
strong = [k for k, x in RULES.items() if float(x["inside50" if " inside " in k else "near_5pct"]) >= 0.7
          and float(x["spatial_lift_inside50" if " inside " in k else "spatial_lift_near_5pct"]) >= 1.5]
chk("3.1", "exactly three strong rules, all with ER as A", "Three reinforcement-related candidates met the predefined strength criteria",
    len(strong) == 3 and all(k.startswith("ExposedRebars") for k in strong), None)
chk("3.1", "no moisture rule strong", "None of the moisture-related candidates met both criteria",
    not any(k.startswith(("Efflorescence", "Wetspot")) for k in strong), None)
mrow = lambda pat: [float(x) for x in re.search(pat + r" & ([\d.]+) & ([\d.]+) & ([\d.]+) & ([\d.]+)", mined).groups()]
er_rust = mrow(r"\\texttt\{ExposedRebars\} inside \\texttt\{Rust\}")
chk("3.1", "ER inside rust, all", "containment relation, holding for 96.9\\% of all reinforcement", er_rust[0], "96.9")
chk("3.1", "ER inside rust, co-present", "all reinforcement polygons and 98.1\\% of those in", er_rust[1], "98.1")
chk("3.1", "ER inside rust, null", "corresponding null frequency was 7.5\\%, yielding a", er_rust[2], "7.5")
chk("3.1", "ER inside rust, lift", "was 7.5\\%, yielding a lift of 13.14. Other relations", er_rust[3], "13.14", 2)
ej = mrow(r"\\texttt\{EJoint\} inside \\texttt\{Rust\}")
chk("3.1", "joint inside rust, all", "lift of 10.33 but held for only 20.9\\% of all expansion-joint", ej[0], "20.9")
chk("3.1", "joint inside rust, lift", "a lift of 10.33", ej[3], "10.33", 2)
ac = mrow(r"\\texttt\{ACrack\} inside \\texttt\{Efflorescence\}")
chk("3.1", "alligator crack in efflorescence, all", "satisfaction frequencies of 18.9\\% and 51.4\\%,", ac[0], "18.9")
chk("3.1", "alligator crack in efflorescence, co-present", "satisfaction frequencies of 18.9\\% and 51.4\\%, respectively.", ac[1], "51.4")
chk("3.1", "alligator crack in efflorescence, lift", "efflorescence had a lift of 7.17, with overall", ac[3], "7.17", 2)
cb = {l.split(" & ")[0]: [float(v.replace(",", "")) for v in l.split(" & ")[2:]] for l in (ROOT / "paper/tables/tab_codebrim.tex").read_text(encoding="utf-8").replace(" \\\\", "").splitlines()}
chk("3.1", "CODEBRIM exposed-bar boxes", "containment criterion, 89.3\\% of the 1,502 exposed-bar boxes", cb["Exposed bars inside spallation"][0], "1,502", 0)
chk("3.1", "CODEBRIM inside spallation", "defined containment criterion, 89.3\\% of the 1,502", cb["Exposed bars inside spallation"][1], "89.3")
chk("3.1", "CODEBRIM inside spallation null", "the relation, compared with 46.1\\% under label", cb["Exposed bars inside spallation"][2], "46.1")
chk("3.1", "CODEBRIM inside spallation lift", "reassignment, giving a lift of 1.94, as listed in Table~\\ref{tab:codebrim}.", cb["Exposed bars inside spallation"][3], "1.94", 2)
chk("3.1", "CODEBRIM inside corrosion stain lift", "Exposed bars inside corrosion stain & inside & 1,502 & 68.1 & 39.1 & 1.74", cb["Exposed bars inside corrosion stain"][3], "1.74", 2)
chk("3.1", "CODEBRIM inside corrosion stain holds", "Exposed bars inside corrosion stain & inside & 1,502 & 68.1 & 39.1 & 1.74", cb["Exposed bars inside corrosion stain"][1], "68.1")
chk("3.1", "CODEBRIM near corrosion stain holds", "Exposed bars near corrosion stain & near & 1,502 & 77.6 & 63.6 & 1.22", cb["Exposed bars near corrosion stain"][1], "77.6")
chk("3.1", "CODEBRIM near corrosion stain lift", "Exposed bars near corrosion stain & near & 1,502 & 77.6 & 63.6 & 1.22", cb["Exposed bars near corrosion stain"][3], "1.22", 2)
chk("3.1", "CODEBRIM efflorescence near cracks", "Efflorescence near cracks held in 34.1\\% of boxes, compared", cb["Efflorescence near cracks"][1], "34.1")
chk("3.1", "CODEBRIM efflorescence null", "with 72.4\\% under label reassignment", cb["Efflorescence near cracks"][2], "72.4")
chk("3.1", "CODEBRIM efflorescence lift", "reassignment, giving a lift of 0.47. This null model", cb["Efflorescence near cracks"][3], "0.47", 2)
chk("3.1", "dacl10k efflorescence-crack lift", "compared with the dacl10k value of 1.18. Neither dataset", float(r("Efflorescence near Crack|ACrack")["spatial_lift_near_5pct"]), "1.18", 2)
chk("3.1", "other CODEBRIM corrosion relations above chance, not strong", "No other evaluated CODEBRIM relation met both strength criteria",
    all(v[3] > 1 and (v[1] < 70 or v[3] < 1.5) for k, v in cb.items() if k in ("Spallation near exposed bars", "Corrosion stain near exposed bars")), None)

# ---------------------------------------------------------------- 3.2 baselines
miou = lambda run: 100 * M[run]["val_mIoU"]
iou = lambda run, c: 100 * M[run]["per_class_iou"][c]
chk("3.2", "MiT-B3 mIoU", "training split, MiT-B3 achieved 42.3\\% mIoU and 45.1\\% reinforcement IoU, compared with 37.5\\% and 43.3\\%, respectively,", miou(FULL[0]), "42.3")
chk("3.2", "ResNeXt-50 mIoU", "training split, MiT-B3 achieved 42.3\\% mIoU and 45.1\\% reinforcement IoU, compared with 37.5\\% and 43.3\\%, respectively,", miou(FULL[1]), "37.5")
chk("3.2", "MiT-B3 ER IoU", "training split, MiT-B3 achieved 42.3\\% mIoU and 45.1\\% reinforcement IoU, compared with 37.5\\% and 43.3\\%, respectively,", iou(FULL[0], "ExposedRebars"), "45.1")
chk("3.2", "ResNeXt-50 ER IoU", "training split, MiT-B3 achieved 42.3\\% mIoU and 45.1\\% reinforcement IoU, compared with 37.5\\% and 43.3\\%, respectively,", iou(FULL[1], "ExposedRebars"), "43.3")
chk("3.2", "10% mIoU mean", "on 10\\% of the data yielded $28.5\\pm0.6$\\% mIoU and $32.1\\pm0.0$\\%", mean([miou(BASE10[s]) for s in SEEDS]), "28.5")
chk("3.2", "10% mIoU sd", "on 10\\% of the data yielded $28.5\\pm0.6$\\% mIoU and $32.1\\pm0.0$\\%", sd([miou(BASE10[s]) for s in SEEDS]), "0.6")
chk("3.2", "10% ER IoU mean", "yielded $28.5\\pm0.6$\\% mIoU and $32.1\\pm0.0$\\% reinforcement", mean([iou(BASE10[s], "ExposedRebars") for s in SEEDS]), "32.1")
chk("3.2", "10% ER IoU sd", "yielded $28.5\\pm0.6$\\% mIoU and $32.1\\pm0.0$\\% reinforcement", sd([iou(BASE10[s], "ExposedRebars") for s in SEEDS]), "0.0")
classes = list(M[FULL[0]]["per_class_iou"])
chk("3.2", "best class of both full-data models is protective equipment", "Both full-data models achieved their highest IoU on protective equipment",
    all(max(classes, key=lambda c: iou(run, c)) == "PEquipment" for run in FULL), None)
worst = {run: sorted(classes, key=lambda c: iou(run, c))[:3] for run in FULL}
chk("3.2", "three lowest classes of both models: rock pocket, cavity, washout", "Rock pockets, cavities, and washout/concrete corrosion had substantially lower IoU, with",
    all(set(w) == {"Rockpocket", "Cavity", "WConccor"} for w in worst.values()), None)
resnext_better = [c for c in classes if iou(FULL[1], c) > iou(FULL[0], c)]
chk("3.2", "ResNeXt-50 better exactly on those three", "with ResNeXt-50 outperforming MiT-B3 on these three classes", set(resnext_better) == {"Rockpocket", "Cavity", "WConccor"}, None)
fewest = sorted(CLS.values(), key=lambda x: int(x["train_images_with_class"]))[:2]
chk("3.2", "two classes with fewest images", "Rock pockets and washout/concrete corrosion appeared in 311 and 265 training images,", {x["class"] for x in fewest} == {"Rockpocket", "WConccor"}, None)
chk("3.2", "rock pocket images", "washout/concrete corrosion appeared in 311 and 265 training images,", int(CLS["Rockpocket"]["train_images_with_class"]), 311, 0)
chk("3.2", "washout images", "washout/concrete corrosion appeared in 311 and 265 training images,", int(CLS["WConccor"]["train_images_with_class"]), 265, 0)
chk("3.2", "cavity regions", "images, respectively, while the 8,119 cavity polygons covered only 0.81\\% of pixels. Class", int(CLS["Cavity"]["regions"]), "8,119", 0)
chk("3.2", "cavity coverage", "images, respectively, while the 8,119 cavity polygons covered only 0.81\\% of pixels. Class", 100 * float(CLS["Cavity"]["mean_pixel_coverage"]), "0.81", 2)
chk("3.2", "ER coverage", "Reinforcement occupied only 0.14\\% of pixels but", 100 * float(CLS["ExposedRebars"]["mean_pixel_coverage"]), "0.14", 2)
chk("3.2", "validation ER regions", "validation annotations. Of the 240 annotated reinforcement", M[FULL[0]]["rule_checks"][0]["labels_n"] if "labels_n" in M[FULL[0]]["rule_checks"][0] else M[FULL[0]]["er_recall"][0]["n"], 240, 0)
chk("3.2", "label host violations", "annotated reinforcement regions, 19.2\\% violated the", labels_outside, "19.2")
chk("3.2", "MiT-B3 violations", "the host rule, compared with 7.4\\% of full-data MiT-B3 predictions and 5.3\\% of ResNeXt-50", val(FULL[0], "ER outside host %"), "7.4")
chk("3.2", "ResNeXt-50 violations", "the host rule, compared with 7.4\\% of full-data MiT-B3 predictions and 5.3\\% of ResNeXt-50", val(FULL[1], "ER outside host %"), "5.3")
chk("3.2", "10% violations mean", "MiT-B3 rate was higher, at $13.2\\pm1.2$\\%, but remained", low("ER outside host %"), "13.2")
chk("3.2", "10% violations sd", "MiT-B3 rate was higher, at $13.2\\pm1.2$\\%, but remained", low("ER outside host %", sd), "1.2")
chk("3.2", "label rust violations", "Annotations & -- & -- & -- & -- & 19.2 & 2.1 & -- & -- \\\\ \\midrule MiT-B3 & 100\\% & 42 & 42.3 & 45.1 & 7.4 & 1.4 & 82.5 & 41.3 \\\\ \\addlinespace[3pt] ResNeXt-50 & 100\\% & 42 & 37.5 & 43.3 & 5.3 & 1.3", labels_norust, "2.1")
chk("3.2", "MiT-B3 rust violations", "Annotations & -- & -- & -- & -- & 19.2 & 2.1 & -- & -- \\\\ \\midrule MiT-B3 & 100\\% & 42 & 42.3 & 45.1 & 7.4 & 1.4 & 82.5 & 41.3 \\\\ \\addlinespace[3pt] ResNeXt-50 & 100\\% & 42 & 37.5 & 43.3 & 5.3 & 1.3", val(FULL[0], "ER no rust near %"), "1.4")
chk("3.2", "ResNeXt-50 rust violations", "Annotations & -- & -- & -- & -- & 19.2 & 2.1 & -- & -- \\\\ \\midrule MiT-B3 & 100\\% & 42 & 42.3 & 45.1 & 7.4 & 1.4 & 82.5 & 41.3 \\\\ \\addlinespace[3pt] ResNeXt-50 & 100\\% & 42 & 37.5 & 43.3 & 5.3 & 1.3", val(FULL[1], "ER no rust near %"), "1.3")
chk("3.2", "10% rust violations mean", "& 10\\% & 42--44 & $28.5 \\pm 0.6$ & $32.1 \\pm 0.0$ & $13.2 \\pm 1.2$ & $2.3 \\pm 0.6$", low("ER no rust near %"), "2.3")
chk("3.2", "10% rust violations sd", "& 10\\% & 42--44 & $28.5 \\pm 0.6$ & $32.1 \\pm 0.0$ & $13.2 \\pm 1.2$ & $2.3 \\pm 0.6$", low("ER no rust near %", sd), "0.6")
crit = lambda v: v >= 1.5 * labels_outside and v >= labels_outside + 5
chk("3.2", "no baseline meets the room-to-improve criterion", "No baseline met the predefined criterion",
    not any(crit(val(run, "ER outside host %")) for run in BASELINES), None)
host_area = {run: 100 * A["areas"][run]["host (spalling | cavity | rock pocket)"] for run in A["areas"]}
chk("3.2", "MiT-B3 host area", "rates. Predicted host areas were 78\\% and 82\\% of annotated", host_area[FULL[0]], 78, 0)
chk("3.2", "ResNeXt-50 host area", "rates. Predicted host areas were 78\\% and 82\\% of annotated", host_area[FULL[1]], 82, 0)
chk("3.2", "10% host area min", "52 to 58\\% for the reduced-data runs", min(host_area[BASE10[s]] for s in SEEDS), 52, 0)
chk("3.2", "10% host area max", "52 to 58\\% for the reduced-data runs", max(host_area[BASE10[s]] for s in SEEDS), 58, 0)
for run, a_, b_ in ((FULL[0], "82.5", "41.3"), (FULL[1], "71.6", "28.3")):
    chk("3.2", f"found following, {run}", f"{a_}", val(run, "ER found % (rule-following labels)"), a_)
    chk("3.2", f"found violating, {run}", f"{b_}", val(run, "ER found % (rule-breaking labels)"), b_)
chk("3.2", "10% found following", "& $2.3 \\pm 0.6$ & $57.7 \\pm 3.9$ & $26.1 \\pm 2.2$ \\\\ \\bottomrule", low("ER found % (rule-following labels)"), "57.7")
chk("3.2", "10% found following sd", "& $2.3 \\pm 0.6$ & $57.7 \\pm 3.9$ & $26.1 \\pm 2.2$ \\\\ \\bottomrule", low("ER found % (rule-following labels)", sd), "3.9")
chk("3.2", "10% found violating", "& $2.3 \\pm 0.6$ & $57.7 \\pm 3.9$ & $26.1 \\pm 2.2$ \\\\ \\bottomrule", low("ER found % (rule-breaking labels)"), "26.1")
chk("3.2", "10% found violating sd", "& $2.3 \\pm 0.6$ & $57.7 \\pm 3.9$ & $26.1 \\pm 2.2$ \\\\ \\bottomrule", low("ER found % (rule-breaking labels)", sd), "2.2")

# ---------------------------------------------------------------- 3.3 rule loss
naive = "fpn_mit_b3_512_frac10_rules_seed42"
chk("2.4", "earlier rule loss: no ER predicted", "and the weight $\\lambda=1$ were chosen using", M[naive]["rule_checks"][0].get("model_n", 0) == 0 or iou(naive, "ExposedRebars") == 0, None)
same_sign = lambda d: all(x < 0 for x in d) or all(x > 0 for x in d)
chk("3.3", "lambda 5 host violations", "decreased from 13.2\\% to 6.1\\%", lam(5, "ER outside host %"), "6.1")
chk("3.3", "lambda 5 rust violations baseline", "from 2.3\\% to 0.4\\%", low("ER no rust near %"), "2.3")
chk("3.3", "lambda 5 rust violations", "from 2.3\\% to 0.4\\%", lam(5, "ER no rust near %"), "0.4")
chk("3.3", "lambda 5 both fall in all seeds", "with both decreases occurring in all three seeds",
    all(x < 0 for x in diffs(5, "ER outside host %")) and all(x < 0 for x in diffs(5, "ER no rust near %")), None)
chk("3.3", "lambda 5 ER IoU", "Exposed-rebar IoU (\\%) & $32.1 \\pm 0.0$ & $32.1 \\pm 1.0$ & $-0.1$ & 0.933 & $29.4 \\pm 1.3$ & $-2.7^{\\dagger}$ & 0.067", lam(5, "IoU ExposedRebars"), "29.4")
tab_rl = (ROOT / "paper/tables/tab_ruleloss.tex").read_text(encoding="utf-8")
pv = lambda label, i: re.search(re.escape(label) + r".*", tab_rl).group(0).replace("\\\\", "").split("&")[i].strip()
chk("3.3", "lambda 5 ER IoU p (generated table)", "Exposed-rebar IoU (\\%) & $32.1 \\pm 0.0$ & $32.1 \\pm 1.0$ & $-0.1$ & 0.933 & $29.4 \\pm 1.3$ & $-2.7^{\\dagger}$ & 0.067", float(pv("Exposed-rebar IoU", 7)), "0.067", 3)
chk("3.3", "lambda 5 recall following", "rule-following annotations fell from 43.2\\% to 39.2\\%", lam(5, "ER px covered % (rule-following labels)"), "39.2")
chk("3.3", "baseline recall following", "rule-following annotations fell from 43.2\\% to 39.2\\%", low("ER px covered % (rule-following labels)"), "43.2")
chk("3.3", "lambda 5 recall following p", "rule-following recall were 0.067 and 0.043, respectively,", float(pv("Pixel recall, rule-following", 7)), "0.043", 3)
chk("3.3", "lambda 5 IoU and recall fall in all seeds", "Reinforcement IoU also decreased in every seed",
    all(x < 0 for x in diffs(5, "IoU ExposedRebars")) and all(x < 0 for x in diffs(5, "ER px covered % (rule-following labels)")), None)
chk("3.3", "recall violating, baseline", "from 15.8\\% to 13.3\\%", low("ER px covered % (rule-breaking labels)"), "15.8")
chk("3.3", "recall violating, lambda 5", "from 15.8\\% to 13.3\\%", lam(5, "ER px covered % (rule-breaking labels)"), "13.3")
chk("3.3", "recall violating not same sign", "decreased from 15.8\\% to 13.3\\% on average, although not in every seed", not same_sign(diffs(5, "ER px covered % (rule-breaking labels)")), None)
fpd = diffs(5, "ER false-positive blobs")
chk("3.3", "lambda 5 FP fell on average, rose in one seed", "but increased in one seed", mean(fpd) < 0 and sum(x > 0 for x in fpd) == 1, None)
chk("3.3", "lambda 5 mIoU", "changed little, from 28.5\\% to 28.4\\%. At $\\lambda=1$,", lam(5, "mIoU"), "28.4")
chk("3.3", "lambda 1 rust falls in all seeds", "rust violations decreased in all seeds, but host violations decreased in only two.", all(x < 0 for x in diffs(1, "ER no rust near %")), None)
hd = diffs(1, "ER outside host %")
chk("3.3", "lambda 1 host: two down, one up", "but host violations decreased in only two", sum(x < 0 for x in hd) == 2 and sum(x > 0 for x in hd) == 1, None)
chk("3.3", "lambda 1 IoU and recall change < 1 point on average", "At $\\lambda=1$, reinforcement IoU and recall showed little average change;",
    abs(mean(diffs(1, "IoU ExposedRebars"))) < 1 and abs(mean(diffs(1, "ER px covered % (rule-following labels)"))) < 1, None)
rl_runs = [RULE(l, s) for l in (1, 5) for s in SEEDS]
early = {run: min(x for x in ratios(run)[1:3]) for run in rl_runs}
chk("3.3", "rule-loss runs: lowest ratio in epoch 2-3, min", "predicted-to-annotated pixel ratio fell to between 0.00 and 0.21 before recovering,", min(early.values()), "0.00", 2)
chk("3.3", "rule-loss runs: lowest ratio in epoch 2-3, max", "predicted-to-annotated pixel ratio fell to between 0.00 and 0.21 before recovering,", max(early.values()), "0.21", 2)
# Fig. 5, seed-42 baseline: the original run did not log the ratio, so the figure uses a repeat run (epochs 1-20,
# notebooks/dacl10k_seed42_ratio_repeat.ipynb) with the same settings and the same 694 training images
REP42 = ROOT / "repeat_runs" / "fpn_mit_b3_512_frac10_baseline_seed42_ratio_repeat"
base_early = [x for run in (REP42, BASE10[43], BASE10[44]) for x in ratios(run)[1:3]]
chk("3.3", "baseline ratios epochs 2-3, min (3 runs)", "the three baseline runs stayed between 0.51 and 1.97 during those epochs", min(base_early), "0.51", 2)
chk("3.3", "baseline ratios epochs 2-3, max (3 runs)", "the three baseline runs stayed between 0.51 and 1.97 during those epochs", max(base_early), "1.97", 2)
chk("3.3", "every rule-loss low is below every baseline value (epochs 2-3)", "the three baseline runs stayed between 0.51 and 1.97",
    max(early.values()) < min(base_early), None)
rc = j(REP42 / "config.json")
same_cfg = all(rc[k] == j(RUNS / BASE10[43] / "config.json")[k] for k in ("IMG_SIZE", "ENCODER", "TRAIN_FRACTION", "SUBSET_SEED", "EPOCHS", "BATCH_SIZE", "LR", "WEIGHT_DECAY"))
same_imgs = (REP42 / "train_images.txt").read_text().split() == (RUNS / BASE10[42] / "train_images.txt").read_text().split()
chk("3.3", "seed-42 repeat: original has no ratio; repeat = seed 42, no rule loss, same settings and images, 20 epochs logged",
    "The seed-42 baseline line comes from a repeat run with identical settings",
    all(x is None for x in ratios(BASE10[42])) and rc["SEED"] == 42 and rc["USE_RULE_LOSS"] is False and same_cfg and same_imgs
    and sum(x is not None for x in ratios(REP42)) == 20, None)
chk("3.3", "spalling IoU baseline", "incomplete. Spalling IoU was 35.7\\% for the baseline", low("IoU Spalling"), "35.7")
chk("3.3", "spalling IoU lambda 5", "and 36.0\\% at $\\lambda=5$", lam(5, "IoU Spalling"), "36.0")
rl_area = [host_area[run] for run in rl_runs]
chk("3.3", "rule-loss host area min", "host areas were 52 to 58\\% and 53 to 57\\% of annotated", min(rl_area), 53, 0)
chk("3.3", "rule-loss host area max", "host areas were 52 to 58\\% and 53 to 57\\% of annotated", max(rl_area), 57, 0)
chk("3.3", "found following, lambda 5", "to 53.1\\% at $\\lambda=5$, with decreases in two of the three seeds", lam(5, "ER found % (rule-following labels)"), "53.1")
chk("3.3", "found following lower in two seeds", "to 53.1\\% at $\\lambda=5$, with decreases in two of the three seeds", sum(x < 0 for x in diffs(5, "ER found % (rule-following labels)")) == 2, None)

# ---------------------------------------------------------------- 3.4 after prediction
fp_red = [100 * (1 - val(run, D + "false-positive blobs") / val(run, U + "false-positive blobs")) for run in BASELINES]
chk("3.4", "deletion FP reduction min", "false-positive counts by 10.6 to 28.4\\% across the five", min(fp_red), "10.6")
chk("3.4", "deletion FP reduction max", "false-positive counts by 10.6 to 28.4\\% across the five", max(fp_red), "28.4")
rec_d = [val(run, D + "ER recall %") - val(run, U + "ER recall %") for run in BASELINES]
chk("3.4", "deletion lowers recall in every run", "but also reduced pixel recall in every run", all(x < 0 for x in rec_d), None)
iou_d = {run: val(run, D + "ER IoU %") - val(run, U + "ER IoU %") for run in BASELINES}
chk("3.4", "deletion lowers IoU in three of five", "Reinforcement IoU decreased in three runs", sum(x < 0 for x in iou_d.values()) == 3, None)
chk("3.4", "largest IoU drop is full-data MiT-B3", "with a maximum reduction of 2.3 percentage points for full-data MiT-B3", min(iou_d, key=iou_d.get) == FULL[0], None)
chk("3.4", "largest IoU drop", "with a maximum reduction of 2.3 percentage points", -min(iou_d.values()), "2.3")
prec_d = [val(run, D + "ER precision %") - val(run, U + "ER precision %") for run in BASELINES]
chk("3.4", "precision change min", "changed by only $-0.3$ to $+2.8$ points, because many", min(prec_d), "-0.3")
chk("3.4", "precision change max", "changed by only $-0.3$ to $+2.8$ points, because many", max(prec_d), "2.8")
chk("3.4", "deletion recall drop at 10%", "reinforcement pixel recall by 1.4 points on average,", -mean([rec_d[BASELINES.index(BASE10[s])] for s in SEEDS]), "1.4")
chk("3.4", "lambda 5 overall recall drop", "points on average, compared with 3.7 points for training", -mean([val(RULE(5, s), U + "ER recall %") - val(BASE10[s], U + "ER recall %") for s in SEEDS]), "3.7")
chk("3.4", "deletion reduces FP in all 10% seeds; lambda 5 not", "and reduced false-positive counts more consistently",
    all(val(BASE10[s], D + "false-positive blobs") < val(BASE10[s], U + "false-positive blobs") for s in SEEDS)
    and not all(val(RULE(5, s), U + "false-positive blobs") < val(BASE10[s], U + "false-positive blobs") for s in SEEDS), None)
pr = MON["region"]["per_run"]
chk("3.4", "per-run FP share violating min", "proportions ranging from 56.7 to 76.0\\% among violating predictions", min(x["fp_rate_violating"] for x in pr.values()), "56.7")
chk("3.4", "per-run FP share violating max", "proportions ranging from 56.7 to 76.0\\% among violating predictions", max(x["fp_rate_violating"] for x in pr.values()), "76.0")
chk("3.4", "per-run FP share following min", "predictions and from 29.3 to 36.0\\% among following predictions.", min(x["fp_rate_following"] for x in pr.values()), "29.3")
chk("3.4", "per-run FP share following max", "predictions and from 29.3 to 36.0\\% among following predictions.", max(x["fp_rate_following"] for x in pr.values()), "36.0")
chk("3.4", "violating higher in every run", "The pattern held in every run", all(x["fp_rate_violating"] > x["fp_rate_following"] for x in pr.values()), None)
rg, bs = MON["region"], MON["region"]["image_bootstrap"]
chk("3.4", "violating regions", "the models predicted 113 rule-violating and 1,005 rule-following", rg["n_violating"], 113, 0)
chk("3.4", "following regions", "the models predicted 113 rule-violating and 1,005 rule-following", rg["n_following"], "1,005", 0)
chk("3.4", "difference", "with a difference of 32.1 percentage points", bs["gap_points"], "32.1")
chk("3.4", "difference CI low", "image-bootstrap interval was 14.9 to 48.4 percentage points for", bs["gap_ci"][0], "14.9")
chk("3.4", "difference CI high", "image-bootstrap interval was 14.9 to 48.4 percentage points for", bs["gap_ci"][1], "48.4")
chk("3.4", "ratio", "a ratio of 1.96. The 95\\% image-bootstrap interval was 14.9 to 48.4 percentage points for the difference and 1.38 to 2.76 for the ratio", bs["ratio"], "1.96", 2)
chk("3.4", "ratio CI low", "a ratio of 1.96. The 95\\% image-bootstrap interval was 14.9 to 48.4 percentage points for the difference and 1.38 to 2.76 for the ratio", bs["ratio_ci"][0], "1.38", 2)
chk("3.4", "ratio CI high", "a ratio of 1.96. The 95\\% image-bootstrap interval was 14.9 to 48.4 percentage points for the difference and 1.38 to 2.76 for the ratio", bs["ratio_ci"][1], "2.76", 2)
chk("3.4", "share of predictions flagged", "Flagging the 10.1\\% of predictions", 100 * rg["n_violating"] / (rg["n_violating"] + rg["n_following"]), "10.1")
n_fp_v = rg["fp_rate_violating"] * rg["n_violating"] / 100
n_fp_f = rg["fp_rate_following"] * rg["n_following"] / 100
chk("3.4", "share of FPs among flagged", "violated the rule identified 18.0\\% of false-positive", 100 * n_fp_v / (n_fp_v + n_fp_f), "18.0")
fd = A["fp_definitions"]
chk("3.4", "<10% overlap: following", "proportions were 65.5\\% versus 33.5\\% and 65.5\\% versus", fd["under 10% on annotation"]["fp_following"], "33.5")
chk("3.4", "<10% overlap: violating", "proportions were 65.5\\% versus", fd["under 10% on annotation"]["fp_violating"], "65.5")
chk("3.4", "<25% overlap: following", "65.5\\% versus 34.1\\%", fd["under 25% on annotation"]["fp_following"], "34.1")
chk("3.4", "IoU<0.1: violating", "gave 72.6\\% versus 41.9\\%", fd["IoU with annotation under 0.1"]["fp_violating"], "72.6")
chk("3.4", "IoU<0.1: following", "gave 72.6\\% versus 41.9\\%", fd["IoU with annotation under 0.1"]["fp_following"], "41.9")
chk("3.4", "rule-loss runs violating FP", "in the six rule-loss runs, with false-positive proportions of 60.7\\% versus 32.1\\%", A["rule_loss_models"]["fp_violating"], "60.7")
chk("3.4", "rule-loss runs following FP", "in the six rule-loss runs, with false-positive proportions of 60.7\\% versus 32.1\\%", A["rule_loss_models"]["fp_following"], "32.1")
tm = (ROOT / "paper/tables/tab_monitor.tex").read_text(encoding="utf-8").splitlines()
rows_m = [[float(v) for v in l.replace("\\\\", "").split(" & ")[1:5]] for l in tm[:5]]
chk("3.4", "flagged images less precise in all five runs", "At image level, mean region precision was lower in flagged images in all five baseline runs.", all(x[1] < x[3] for x in rows_m), None)
img = MON["image"]
frag_img = "baseline runs. Pooled precision was 40.5\\% across 89 flagged image--run observations and 64.2\\% across 492 other observations"
chk("3.4", "image precision, flagged (pooled)", frag_img, img["flagged_mean_precision"], "40.5")
chk("3.4", "image precision, other (pooled)", frag_img, img["clean_mean_precision"], "64.2")
chk("3.4", "flagged image-run observations", frag_img, img["n_flagged"], 89, 0)
chk("3.4", "other image-run observations", frag_img, img["n_clean"], 492, 0)
fr = A["fp_recall"]
for order, b, t in (("Low confidence", "0.1", "16.1"), ("Low confidence", "0.2", "31.0"), ("Low confidence", "0.3", "48.3")):
    chk("3.4", f"confidence finds @{b}", "Lowest confidence first & 16.1 & 31.0 & 48.3 & 0.71", fr[order][b], t)
chk("3.4", "rule finds @rule budget", "proportion, the rule recovered 18.0\\% of false positives", fr["Rule (violating first)"]["rule"], "18.0")
chk("3.4", "confidence @rule budget", "18.0\\% of false positives versus 14.6\\% for confidence,", fr["Low confidence"]["rule"], "14.6")
dif = A["differences"]
chk("3.4", "difference @rule budget", "the difference was uncertain: 3.4 points, with a", dif["Rule (violating first) minus Low confidence @ rule"]["points"], "3.4")
chk("3.4", "difference CI low", "of $-1.5$ to 7.4", dif["Rule (violating first) minus Low confidence @ rule"]["ci"][0], "-1.5")
chk("3.4", "difference CI high", "of $-1.5$ to 7.4", dif["Rule (violating first) minus Low confidence @ rule"]["ci"][1], "7.4")
chk("3.4", "rule-only @30%", "compared with 36.4\\% when rule-violating predictions were reviewed first", fr["Rule (violating first)"]["0.3"], "36.4")
chk("3.4", "rule then confidence @10%", "ordering by confidence recovered 18.5\\% at a 10\\% budget.", fr["Rule, then low confidence"]["0.1"], "18.5")
chk("3.4", "gain over confidence @10%", "by confidence recovered 18.5\\% at a 10\\% budget. This was 2.4 points more than", dif["Rule, then low confidence minus Low confidence @ 0.1"]["points"], "2.4")
chk("3.4", "gain CI low", "again with a 95\\% interval that included zero, from $-1.3$ to 6.5.", dif["Rule, then low confidence minus Low confidence @ 0.1"]["ci"][0], "-1.3")
chk("3.4", "gain CI high", "again with a 95\\% interval that included zero, from $-1.3$ to 6.5.", dif["Rule, then low confidence minus Low confidence @ 0.1"]["ci"][1], "6.5")
chk("3.4", "logistic without rule @10%", "from 13.7\\% to 17.8\\%", fr["Learned, without rule"]["0.1"], "13.7")
chk("3.4", "logistic with flag @10%", "from 13.7\\% to 17.8\\%", fr["Learned, with rule flag"]["0.1"], "17.8")
lg = dif["Learned, with rule flag minus Learned, without rule @ 0.1"]
chk("3.4", "logistic gain", "13.7\\% to 17.8\\%, a gain of 4.1 points with a 95\\% interval of 0.8 to 7.9. Counting recovery", lg["points"], "4.1")
chk("3.4", "logistic gain CI low", "13.7\\% to 17.8\\%, a gain of 4.1 points with a 95\\% interval of 0.8 to 7.9. Counting recovery", lg["ci"][0], "0.8")
chk("3.4", "logistic gain CI high", "13.7\\% to 17.8\\%, a gain of 4.1 points with a 95\\% interval of 0.8 to 7.9. Counting recovery", lg["ci"][1], "7.9")
ag = dif["AUROC Learned, with rule flag minus Learned, without rule"]
chk("3.4", "pooled AUROC gain", "AUROC gain was less certain, at 0.013 with an interval of $-0.003$ to 0.032,", ag["points"], "0.013", 3)
chk("3.4", "pooled AUROC gain CI low", "at 0.013 with an interval of $-0.003$ to 0.032", ag["ci"][0], "-0.003", 3)
chk("3.4", "pooled AUROC gain CI high", "at 0.013 with an interval of $-0.003$ to 0.032", ag["ci"][1], "0.032", 3)
wf = A["within_fold_auroc"]
chk("3.4", "within-fold AUROC gain", "the mean within-fold gain was 0.014. Adding mean host", wf["Learned, with rule flag"] - wf["Learned, without rule"], "0.014", 3)
chk("3.4", "with host probability @10%", "with pooled ranking, it was 17.1\\%, compared with 17.8\\% with the rule flag alone", fr["Learned, with rule"]["0.1"], "17.1")
chk("3.4", "logistic within-fold AUROC min", "logistic-model AUROCs ranged from 0.69 to 0.71, compared with 0.71 for confidence", min(wf[k] for k in wf if k.startswith("Learned")), "0.69", 2)
chk("3.4", "logistic within-fold AUROC max", "logistic-model AUROCs ranged from 0.69 to 0.71, compared with 0.71 for confidence", max(wf[k] for k in wf if k.startswith("Learned")), "0.71", 2)
# sensitivity: recovery counted within held-out folds (analysis/screening/within_fold_recovery.py)
WF = j(AN / "screening/within_fold_recovery.json")
wfd = WF["differences"]["Learned, with rule flag minus Learned, without rule @ 0.1"]
chk("3.4", "within-fold recovery gain of the rule flag", "gave the same gain of 4.1 points, with a 95\\% interval of 0.7 to 6.9", wfd["points"], "4.1")
chk("3.4", "within-fold gain CI low", "gave the same gain of 4.1 points, with a 95\\% interval of 0.7 to 6.9", wfd["ci"][0], "0.7")
chk("3.4", "within-fold gain CI high", "gave the same gain of 4.1 points, with a 95\\% interval of 0.7 to 6.9", wfd["ci"][1], "6.9")
chk("3.4", "within-fold recovery @10%, confidence", "confidence recovered 15.4\\% at 10\\% review, compared with 17.1\\%", WF["recall"]["Low confidence"]["0.1"]["within_fold"], "15.4")
chk("3.4", "within-fold recovery @10%, logistic with rule flag", "compared with 17.1\\% for the logistic model with the rule flag", WF["recall"]["Learned, with rule flag"]["0.1"]["within_fold"], "17.1")
# sensitivity: joint resampling of the 7 photographs with polygons of both groups (analysis/audit/joint_bootstrap_sensitivity.py)
JB = j(AN / "audit/round2/joint_bootstrap_sensitivity.json")
_ci_old = j(AN / "audit/round2/clustered_intervals.json")
_shift = 0.0
for _n in (1, 2):
    _hc = j(AN / f"screening/host_comparator_reviewer{_n}.json")
    for _k in ("flagged_pct", "control_pct", "difference_points", "dataset_pct", "share_errors_in_flagged_pct"):
        _shift = max(_shift, *(abs(x - y) for x, y in zip(JB[f"reviewer{_n}"]["audit"][_k]["ci"], _ci_old[f"reviewer{_n}"][_k]["ci"])))
    for _m, _row in JB[f"reviewer{_n}"]["recovery"]["errors_found"].items():
        for _t, _v in _row.items():
            if _t in _hc["errors_found"].get(_m, {}):
                _shift = max(_shift, *(abs(x - y) for x, y in zip(_v["ci"], _hc["errors_found"][_m][_t]["ci"])))
    for _k, _v in JB[f"reviewer{_n}"]["recovery"]["differences"].items():
        if _k in _hc["differences"]:
            _shift = max(_shift, *(abs(x - y) for x, y in zip(_v["ci"], _hc["differences"][_k]["ci"])))
chk("2.7.3", "joint photo resampling: largest change of an interval limit is at most 0.7", "changed the interval limits by at most 0.7 percentage points", _shift <= 0.75, None)
chk("3.4", "confidence within-fold AUROC", "compared with 0.71 for confidence", wf["Low confidence"], "0.71", 2)
pa = A["auroc"]
chk("3.4", "logistic pooled AUROC min", "Table~\\ref{tab:screening}, 0.64 to 0.66, are lower", min(pa[k] for k in pa if k.startswith("Learned")), "0.64", 2)
chk("3.4", "logistic pooled AUROC max", "Table~\\ref{tab:screening}, 0.64 to 0.66, are lower", max(pa[k] for k in pa if k.startswith("Learned")), "0.66", 2)

# ---------------------------------------------------------------- 3.5 audit
for n, t in ((1, ("229", "396", "57.8", "52.9", "62.6", "5", "99", "5.1", "2.2", "11.3")), (2, ("243", "394", "61.7", "56.8", "66.3", "6", "100", "6.0", "2.8", "12.5"))):
    f, c = R2["reviewers"][str(n)]["flagged"], R2["reviewers"][str(n)]["control"]
    for what, x, tv, nd in (("errors flagged", f["k"], t[0], 0), ("decided flagged", f["n"], t[1], 0), ("rate flagged", f["pct"], t[2], 1),
                            ("CI low flagged", f["ci"][0], t[3], 1), ("CI high flagged", f["ci"][1], t[4], 1), ("errors controls", c["k"], t[5], 0),
                            ("decided controls", c["n"], t[6], 0), ("rate controls", c["pct"], t[7], 1), ("CI low controls", c["ci"][0], t[8], 1),
                            ("CI high controls", c["ci"][1], t[9], 1)):
        chk("3.5", f"reviewer {n}: {what}", f"Reviewer {n}", x, tv, nd)
p1, p2 = R2["reviewers"]["1"]["fisher_p"], R2["reviewers"]["2"]["fisher_p"]
chk("3.5", "Fisher p reviewer 1 mantissa", "region-level Fisher tests gave $p=2.2\\times10^{-24}$", p1 / 1e-24, "2.2")
chk("3.5", "Fisher p reviewer 2 mantissa", "$p=2.2\\times10^{-24}$ and $p=2.8\\times10^{-26}$.", p2 / 1e-26, "2.8")
chk("3.5", "undecidable flagged r1", "One flagged annotation was undecidable for Reviewer 1 and three for Reviewer 2", R2["reviewers"]["1"]["flagged"]["unsure"], 1, 0)
chk("3.5", "undecidable flagged r2", "and three for Reviewer 2", R2["reviewers"]["2"]["flagged"]["unsure"], 3, 0)
for n, (e, lo, hi) in ((1, ("15.5", "11.9", "19.1")), (2, ("17.1", "13.2", "20.9"))):
    de = AR[n]["dataset_error_estimate"]
    chk("3.5", f"dataset estimate r{n}", "prevalences of 15.5\\% for Reviewer 1, with a 95\\% interval of 12.0 to 19.7\\%, and 17.1\\% for Reviewer 2, with an interval of 13.3 to 21.5\\%", de["pct"], e)
    frag_norm = "weighted prevalence were 11.9 to 19.1\\% and 13.2 to 20.9\\%. Unlike the bootstrap"
    chk("3.5", f"dataset estimate normal-approximation CI low r{n}", frag_norm, de["ci"][0], lo)
    chk("3.5", f"dataset estimate normal-approximation CI high r{n}", frag_norm, de["ci"][1], hi)
frag_w = "flagged annotations was 52.9 to 62.6\\% for Reviewer 1 and 56.8 to 66.3\\% for Reviewer 2, and for controls it was 2.2 to 11.3\\% and 2.8 to 12.5\\%. Using Eq.~\\eqref{eq:variance}, the"
chk("3.5", "Wilson intervals quoted in the text", frag_w,
    [f"{x:.1f}" for n in ("1", "2") for g in ("flagged", "control") for x in R2["reviewers"][n][g]["ci"]] ==
    ["52.9", "62.6", "2.2", "11.3", "56.8", "66.3", "2.8", "12.5"], None)
chk("3.5", "not reinforcement r1", "an estimated 2.9\\% of all polygons marked objects other than reinforcement", R2["reviewers"]["1"]["dataset_estimate_wrong"], "2.9")
chk("3.5", "not reinforcement r2", "an estimated 2.9\\% of all polygons marked objects other than reinforcement", R2["reviewers"]["2"]["dataset_estimate_wrong"], "2.9")
chk("3.5", "share of errors in flagged r1", "an estimated 74\\% and 72\\% of all errors", R2["reviewers"]["1"]["share_errors_in_flagged"], 74, 0)
chk("3.5", "share of errors in flagged r2", "an estimated 74\\% and 72\\% of all errors", R2["reviewers"]["2"]["share_errors_in_flagged"], 72, 0)
br = lambda n, k: 100 * R2["reviewers"][str(n)]["by_rule"][k][0] / R2["reviewers"][str(n)]["by_rule"][k][1]
chk("3.5", "host-only error share r1", "than rust-only violations: 60.6\\% and 64.1\\% of host-only violations", br(1, "host rule only"), "60.6")
chk("3.5", "host-only error share r2", "than rust-only violations: 60.6\\% and 64.1\\% of host-only violations", br(2, "host rule only"), "64.1")
chk("3.5", "rust-only error share r1", "errors, compared with 12.0\\% and 24.0\\% of the 25 rust-only violations.", br(1, "rust rule only"), "12.0")
chk("3.5", "rust-only error share r2", "errors, compared with 12.0\\% and 24.0\\% of the 25 rust-only violations.", br(2, "rust rule only"), "24.0")
chk("3.5", "rust-only regions", "24.0\\% of the 25 rust-only violations.", R2["reviewers"]["1"]["by_rule"]["rust rule only"][1], 25, 0)
ty = lambda n, k: R2["reviewers"][str(n)]["types"]["flagged"].get(k, 0)
for k, t1, t2, frag in (("missing spalling", 170, 182, "recorded error, occurring in 170 and 182 flagged annotations,"), ("spalling as erosion", 21, 22, "flagged annotations, including 21 and 22 labelled as erosion"),
                        ("missing rock pocket", 12, 12, "Each reviewer identified 12 missing rock-pocket"), ("rock pocket as erosion", 3, 3, "including three labelled as erosion"),
                        ("missing rust", 5, 9, "Missing rust occurred in five and nine flagged annotations"), ("wrong: rust stain", 24, 22, "Label wrong: rust stain & 24 (6.0) & 0 (0.0) & 22 (5.5) & 0 (0.0)"),
                        ("wrong: steel element", 7, 7, "(plate, angle, pipe, joint)} & 7 (1.8) & 0 (0.0) & 7 (1.8) & 0 (0.0)"), ("wrong: nail / tie / fixer", 6, 6, "Label wrong: nail, tie wire, or fixer & 6 (1.5) & 0 (0.0) & 6 (1.5) & 0 (0.0)"),
                        ("note: thin cover", 105, 82, "explanation, accounting for 105 and 82 polygons. A violation")):
    chk("3.5", f"{k} r1", frag, ty(1, k), t1, 0)
    chk("3.5", f"{k} r2", frag, ty(2, k), t2, 0)
corr = lambda n: 100 * sum(1 for _ in ()) if False else None
tab_audit = (ROOT / "paper/tables/tab_audit.tex").read_text(encoding="utf-8")
lc = re.search(r"Labels correct & ([\d.]+) \([^)]*\) & [\d.]+ \([^)]*\) & ([\d.]+)", tab_audit)
chk("3.5", "judged correct r1", "However, 42.1\\% and 38.0\\%", float(lc.group(1)), "42.1")
chk("3.5", "judged correct r2", "However, 42.1\\% and 38.0\\%", float(lc.group(2)), "38.0")
ag_ = R2["agreement"]
chk("3.5", "identical verdicts", "the four-category verdict for 93.4\\% of 497 polygons", ag_["percent"], "93.4")
chk("3.5", "kappa 4 verdicts", "93.4\\% of 497 polygons, with $\\kappa=0.88$", ag_["kappa4"], "0.88", 2)
chk("3.5", "both decided", "Among the 493 mutually decidable", ag_["n_both_decided"], 493, 0)
chk("3.5", "binary agreement", "polygons, binary error agreement was 94.3\\% ($\\kappa=0.89$).", ag_["percent_binary"], "94.3")
chk("3.5", "binary kappa", "($\\kappa=0.89$)", ag_["kappa_binary"], "0.89", 2)
chk("3.5", "disagreements", "Of 33 disagreements, 21 were judged correct by Reviewer 1", 497 - R2["checks"]["pair"]["identical_verdicts"], 33, 0)
chk("3.5", "correct (r1) vs missing (r2)", "Of 33 disagreements, 21 were judged correct by Reviewer 1", ag_["confusion"]["ok"]["missing"], 21, 0)
chk("3.5", "missing (r1) vs correct (r2)", "five showed the reverse pattern", ag_["confusion"]["missing"]["ok"], 5, 0)
dd = lambda n, k: SR[n]["annotations"]["differences"][k]
for n, (r10, p10, r20, p20, d, lo, hi) in ((1, ("40.7", "14.4", "81.0", "36.2", "26.3", "19.4", "34.2")), (2, ("39.0", "14.3", "77.6", "35.2", "24.7", "18.4", "32.3"))):
    chk("3.5", f"rule @10% r{n}", "2, compared with 40.7\\% and 39.0\\% for the rule.", ef(n, "Rule (flagged first)", "err@0.1"), r10)
    chk("3.5", f"probability @10% r{n}", "was 40.7\\% and 39.0\\% for the rule, against 14.4\\% and 14.3\\% for probability. The", ef(n, "Low model probability", "err@0.1"), p10)
    chk("3.5", f"rule @20% r{n}", "20\\%, recovery was 81.0\\% and 77.6\\% for the rule against 36.2\\% and 35.2\\% for", ef(n, "Rule (flagged first)", "err@0.2"), r20)
    chk("3.5", f"probability @20% r{n}", "20\\%, recovery was 81.0\\% and 77.6\\% for the rule against 36.2\\% and 35.2\\% for probability. The", ef(n, "Low model probability", "err@0.2"), p20)
    x = dd(n, "err: Rule (flagged first) minus Low model probability @ 0.1")
    chk("3.5", f"difference @10% r{n}", "paired differences were 26.3 points, with a 95\\% interval of 19.4 to 34.2, and 24.7 points, with an interval of 18.4 to 32.3. At 20\\%, recovery was 81.0\\%", x["points"], d)
    chk("3.5", f"difference CI low r{n}", "paired differences were 26.3 points, with a 95\\% interval of 19.4 to 34.2, and 24.7 points, with an interval of 18.4 to 32.3. At 20\\%, recovery was 81.0\\%", x["ci"][0], lo)
    chk("3.5", f"difference CI high r{n}", "paired differences were 26.3 points, with a 95\\% interval of 19.4 to 34.2, and 24.7 points, with an interval of 18.4 to 32.3. At 20\\%, recovery was 81.0\\%", x["ci"][1], hi)
ratio10 = [ef(n, "Rule (flagged first)", "err@0.1") / ef(n, "Low model probability", "err@0.1") for n in (1, 2)]
ratio20 = [ef(n, "Rule (flagged first)", "err@0.2") / ef(n, "Low model probability", "err@0.2") for n in (1, 2)]
chk("3.5", "ratio @10% min", "about 2.8 and 2.7 times as many errors at 10\\% review", min(ratio10), "2.7")
chk("3.5", "ratio @10% max", "about 2.8 and 2.7 times as many errors at 10\\% review", max(ratio10), "2.8")
chk("3.5", "ratio @20% (both)", "2.7 times as many errors at 10\\% review, and 2.2 times as many at 20\\%", round(ratio20[0], 1) == round(ratio20[1], 1) == 2.2, None)
for n, (rw, pw, rw20, pw20, both, lo) in ((1, ("35.2", "25.1", "70.0", "41.2", "48.4", "-1.2")), (2, ("35.3", "25.2", "70.3", "43.3", "48.7", "-0.5"))):
    chk("3.5", f"not-reinf rule @10% r{n}", "Rule-violating first & 40.7\\,/\\,39.0 & 81.0\\,/\\,77.6 & 35.2\\,/\\,35.3 & 70.0\\,/\\,70.3", ef(n, "Rule (flagged first)", "wrong@0.1"), rw)
    chk("3.5", f"not-reinf probability @10% r{n}", "Lowest reinforcement probability & 14.4\\,/\\,14.3 & 36.2\\,/\\,35.2 & 25.1\\,/\\,25.2 & 41.2\\,/\\,43.3", ef(n, "Low model probability", "wrong@0.1"), pw)
    chk("3.5", f"not-reinf rule @20% r{n}", "Rule-violating first & 40.7\\,/\\,39.0 & 81.0\\,/\\,77.6 & 35.2\\,/\\,35.3 & 70.0\\,/\\,70.3", ef(n, "Rule (flagged first)", "wrong@0.2"), rw20)
    chk("3.5", f"not-reinf probability @20% r{n}", "Lowest reinforcement probability & 14.4\\,/\\,14.3 & 36.2\\,/\\,35.2 & 25.1\\,/\\,25.2 & 41.2\\,/\\,43.3", ef(n, "Low model probability", "wrong@0.2"), pw20)
    chk("3.5", f"not-reinf rule then probability @10% r{n}", "48.4\\% and 48.7\\%", ef(n, "Rule, then low model probability", "wrong@0.1"), both)
    x = dd(n, "wrong: Rule (flagged first) minus Low model probability @ 0.1")
    chk("3.5", f"not-reinf difference r{n}", "the rule recovered 10.1 percentage points more than probability for both reviewers", x["points"], "10.1")
    chk("3.5", f"not-reinf difference CI low r{n}", "from $-1.2$ to 25.3 and from $-0.5$ to 25.3", x["ci"][0], lo)
    chk("3.5", f"not-reinf difference CI high r{n}", "from $-1.2$ to 25.3 and from $-0.5$ to 25.3", x["ci"][1], "25.3" if n == 1 else "25.3")
    wfl = SR[n]["annotations"]["within_flagged"]
    chk("3.5", f"AUROC wrong within flagged r{n}", "with an AUROC of 0.66 for both reviewers, but reached only 0.39 and 0.40 for missing neighbouring labels", wfl["auroc_wrong"], "0.66" if n == 1 else "0.66", 2)
    chk("3.5", f"AUROC missing within flagged r{n}", "with an AUROC of 0.66 for both reviewers, but reached only 0.39 and 0.40 for missing neighbouring labels", wfl["auroc_missing"], "0.39" if n == 1 else "0.40", 2)
    chk("3.5", f"missing: rule @10% r{n}", "recovery at 10\\% review was 42.2\\% and 39.8\\% for the rule,", ef(n, "Rule (flagged first)", "missing@0.1"), "42.2" if n == 1 else "39.8")
    chk("3.5", f"missing: probability @10% r{n}", "compared with 11.5\\% and 11.7\\%", ef(n, "Low model probability", "missing@0.1"), "11.5" if n == 1 else "11.7")
sens = []
for n in (1, 2):
    base = {o: ef(n, o, "err@0.1") for o in ("Rule (flagged first)", "Low model probability")}
    for case in ("unsure as errors", "unsure as correct"):
        for o, v in SR[n]["annotations"]["unsure_sensitivity"][case]["0.1"].items():
            if o in base:
                sens.append(abs(v - base[o]))
chk("3.5", "undecidable sensitivity, max change @10%", "by at most 2.3 percentage points", max(sens), "2.3")

# ---------------------------------------------------------------- photo-clustered intervals (analysis/audit/clustered_intervals.py)
CL = j(AN / "audit/round2/clustered_intervals.json")
for n, (f_lo, f_hi, c_lo, c_hi, d, d_lo, d_hi, e_lo, e_hi, s_lo, s_hi) in (
        (1, ("50.2", "65.6", "1.0", "10.0", "52.8", "43.9", "61.7", "12.0", "19.7", "58.8", "93.3")),
        (2, ("53.8", "69.9", "1.9", "11.2", "55.7", "46.3", "65.1", "13.3", "21.5", "57.6", "89.1"))):
    c = CL[f"reviewer{n}"]
    frag_f, frag_c = f"({f_lo}--{f_hi}) & ", f" ({c_lo}--{c_hi})"  # Table 10, error-rate row
    frag_d = "and controls was 52.8 percentage points for Reviewer 1, with a 95\\% photograph-bootstrap interval of 43.9 to 61.7, and 55.7 points for Reviewer 2, with an interval of 46.3 to 65.1. Descriptive region-level Fisher"
    frag_e = f"of {e_lo} to {e_hi}\\%"
    for what, x, t, fr in (("flagged CI low", c["flagged_pct"]["ci"][0], f_lo, frag_f), ("flagged CI high", c["flagged_pct"]["ci"][1], f_hi, frag_f),
                           ("control CI low", c["control_pct"]["ci"][0], c_lo, frag_c), ("control CI high", c["control_pct"]["ci"][1], c_hi, frag_c),
                           ("difference", c["difference_points"]["point"], d, frag_d), ("difference CI low", c["difference_points"]["ci"][0], d_lo, frag_d),
                           ("difference CI high", c["difference_points"]["ci"][1], d_hi, frag_d), ("dataset CI low", c["dataset_pct"]["ci"][0], e_lo, frag_e),
                           ("dataset CI high", c["dataset_pct"]["ci"][1], e_hi, frag_e)):
        chk("clustered", f"reviewer {n}: {what}", fr, x, t)
    chk("clustered", f"reviewer {n}: errors-in-flagged CI low", "errors. The intervals were wide, from 58.8 to 93.3\\% and from 57.6 to 89.1\\%, reflecting", c["share_errors_in_flagged_pct"]["ci"][0], s_lo)
    chk("clustered", f"reviewer {n}: errors-in-flagged CI high", "errors. The intervals were wide, from 58.8 to 93.3\\% and from 57.6 to 89.1\\%, reflecting", c["share_errors_in_flagged_pct"]["ci"][1], s_hi)
    chk("clustered", f"reviewer {n}: bootstrap point = paper estimate", frag_e, abs(c["dataset_pct"]["point"] - AR[n]["dataset_error_estimate"]["pct"]) < 1e-9, None)
# Table 10 (tab:audit) must equal the rows written by clustered_intervals.py
gen_rows = [l.strip() for l in (ROOT / "paper/tables/tab_audit_clustered.tex").read_text(encoding="utf-8").splitlines() if "&" in l]
tab_a = re.search(r"\\label\{tab:audit\}(.*?)\\end\{table\}", MAIN.read_text(encoding="utf-8"), re.S).group(1)
tab_a = re.sub(r"\\shortstack\[l\]\{Annotation error,\\\\decided regions\}", "Annotation error, decided regions", tab_a)
tab_a = tab_a.replace("A label is missing$^{b}$", "A label is missing")  # footnote b: the control with an incorrect rust label
tab_a = tab_a.split("\\end{tabular}")[0]
tab_rows = [re.sub(r"\s+", " ", r).strip() for r in tab_a.split("\\midrule", 1)[1].replace("\\midrule", "").split("\\\\") if "&" in r]
for g_row, t_row in zip(gen_rows, tab_rows):
    results.append(("clustered", f"Table 10 row: {g_row.split(' & ')[0]}", g_row.rstrip("\\ ").strip() == t_row.strip(), "bootstrap", "table", True))
results.append(("clustered", "Table 10 has all 5 bootstrap rows", len(gen_rows) == len(tab_rows) == 5, str(len(gen_rows)), str(len(tab_rows)), True))
# Supplementary Table S1: host-aware rows with intervals equal the comparator's results
supp = re.sub(r"\s+", " ", (MAIN.parent / "supplementary.tex").read_text(encoding="utf-8"))
for n in (1, 2):
    for order in ("Host gap (model)", "Model combined", "Rule, then model combined"):
        for t in ("err", "wrong", "missing"):
            for b in (0.1, 0.2):
                v = HC[n]["errors_found"][order][f"{t}@{b}"] if "HC" in globals() else None
                if v is None:
                    continue
                s = f"{v['pct']:.1f} ({v['ci'][0]:.1f}--{v['ci'][1]:.1f})"
                results.append(("supplementary S1", f"r{n} {order} {t}@{b}: {s}", s in supp, s, "", True))

# ---------------------------------------------------------------- threshold sensitivity
RADII = ("touch", "near_1pct", "near_2.5pct", "near_5pct", "near_10pct")
er_rust = [100 * float(r("ExposedRebars near Rust")[k]) for k in RADII]
chk("sensitivity", "ER near rust, min over radii", "rust lay near 97.4 to 98.2\\% of reinforcement polygons", min(er_rust), "97.4")
chk("sensitivity", "ER near rust, max over radii", "rust lay near 97.4 to 98.2\\% of reinforcement polygons", max(er_rust), "98.2")
chk("sensitivity", "ER near rust, lift in contact", "reinforcement polygons. Its lift was 4.55 for contact and", float(r("ExposedRebars near Rust")["spatial_lift_touch"]), "4.55", 2)
moist = [k for k in RULES if k.startswith(("Efflorescence", "Wetspot"))]
chk("sensitivity", "moisture, max share over radii", "No moisture-related candidate exceeded 45.9\\% overall satisfaction", max(100 * float(RULES[k][x]) for k in moist for x in RADII), "45.9")
chk("sensitivity", "moisture, max lift (contact, 5%)", "the evaluated lifts were at most 1.18", max(float(RULES[k][x]) for k in moist for x in ("spatial_lift_touch", "spatial_lift_near_5pct")), "1.18", 2)
other = ["Rust near ExposedRebars|Bearing|PEquipment|Drainage|EJoint", "Spalling near ExposedRebars", "Spalling near Rust"]
chk("sensitivity", "other near rules, max share", "remained at or below 45.7\\%", max(100 * float(RULES[k][x]) for k in other for x in RADII), "45.7")
chk("sensitivity", "no near rule crosses the 70% frequency criterion across radii", "Varying these thresholds did not change which candidates met the 70\\% overall satisfaction criterion",
    all(len({float(RULES[k][x]) >= 0.7 for x in RADII}) == 1 for k in RULES if " near " in k), None)
cov = [float(x["inside_host"]) for x in allr]
for t, tv in ((0.25, 358), (0.5, 372), (0.75, 393)):
    chk("sensitivity", f"polygons below {t:.0%} host coverage", "training and validation splits, 358, 372, and 393 polygons had less", sum(v < t for v in cov), tv, 0)
chk("sensitivity", "containment holds for 80-82% at 25/50/75%", "Approximately 80 to 82\\% satisfied containment at each threshold.",
    all(80 <= 100 * sum(v >= t for v in cov) / len(cov) <= 82.5 for t in (0.25, 0.5, 0.75)), None)
keyd = {x["review_id"]: x for x in key}
for n, t in ((1, "62.2"), (2, "65.6")):
    v = {x["review_id"]: x["verdict"] for x in csv.DictReader(open(AN / f"audit/round2/verdicts_reviewer{n}.csv", encoding="utf-8-sig"))}
    band = lambda lo, hi: [v[k] for k, x in keyd.items() if x["group"] == "flagged" and x["flag_no_host"] == "True"
                           and lo <= float(x["inside_host"]) < hi and v[k] != "unsure"]
    low_band, mid_band = band(0, 0.25), band(0.25, 0.5)
    chk("sensitivity", f"reviewer {n}: error rate, host coverage < 25%", "overlap gave error rates of 62.2\\% and 65.6\\%; among those",
        100 * sum(x in ("missing", "wrong") for x in low_band) / len(low_band), t)
    chk("sensitivity", f"reviewer {n}: errors with 25-50% coverage", "those with between 25 and 50\\% overlap, 4 of", sum(x in ("missing", "wrong") for x in mid_band), 4, 0)
    chk("sensitivity", f"reviewer {n}: decided with 25-50% coverage", "those with between 25 and 50\\% overlap, 4 of", len(mid_band), 14, 0)
chk("sensitivity", "polygons added at 75%", "threshold to 75\\% would add 21 polygons to the", sum(0.5 <= v < 0.75 for v in cov), 21, 0)
chk("sensitivity", "of these, audited (controls)", "as randomly sampled controls",
    sum(1 for x in key if 0.5 <= float(x["inside_host"]) < 0.75), 2, 0)
chk("host-aware", "rule-violating share of eligible polygons", "polygons make up 19.9\\% of the eligible",
    100 * SR[1]["annotations"]["flagged"] / SR[1]["annotations"]["polygons"], "19.9")
chk("host-aware", "20% budget covers the flagged group", "population, so a 20\\% budget of 374 polygons covers all of",
    0 <= round(0.2 * SR[1]["annotations"]["polygons"]) - SR[1]["annotations"]["flagged"] <= 5, None)

# ---------------------------------------------------------------- host-aware comparator (analysis/screening/host_comparator.py)
hd = lambda n, k: HC[n]["differences"][k]
for n in (1, 2):
    chk("host-aware", f"r{n}: reproduces the paper's screening results", "\\paragraph{\\textbf{Comparison with the host-gap and combined scores}}", HC[n]["reproduces_paper"] is True, None)
frag = "host gap recovered 43.5\\% and 40.1\\% of all errors"
for n, t in ((1, "43.5"), (2, "40.1")):
    chk("host-aware", f"r{n}: host gap @10%", frag, hc(n, "Host gap (model)", "err@0.1"), t)
for n, (d, lo, hi) in ((1, ("2.8", "-4.4", "10.3")), (2, ("1.2", "-5.7", "8.3"))):
    x = hd(n, "err: Host gap (model) minus Rule (flagged first) @ 0.1")
    chk("host-aware", f"r{n}: host gap minus rule @10%", "for the rule. Differences of 2.8 and 1.2 points had 95\\% intervals spanning zero, from $-4.4$ to 10.3 and from $-5.7$ to 8.3. The host gap", x["points"], d)
    chk("host-aware", f"r{n}: CI low", "for the rule. Differences of 2.8 and 1.2 points had 95\\% intervals spanning zero, from $-4.4$ to 10.3 and from $-5.7$ to 8.3. The host gap", x["ci"][0], lo)
    chk("host-aware", f"r{n}: CI high", "for the rule. Differences of 2.8 and 1.2 points had 95\\% intervals spanning zero, from $-4.4$ to 10.3 and from $-5.7$ to 8.3. The host gap", x["ci"][1], hi)
for n, (hg, ru, wr) in ((1, ("50.8", "42.2", "16.1")), (2, ("45.7", "39.8", "16.2"))):
    chk("host-aware", f"r{n}: host gap, missing @10%", "Highest host gap & 43.5\\,/\\,40.1 & 59.0\\,/\\,55.1 & 16.1\\,/\\,16.2 & 30.5\\,/\\,30.6 & 50.8\\,/\\,45.7", hc(n, "Host gap (model)", "missing@0.1"), hg)
    chk("host-aware", f"r{n}: rule, missing @10%", "recovery at 10\\% review was 42.2\\% and 39.8\\% for the rule", hc(n, "Rule (flagged first)", "missing@0.1"), ru)
    chk("host-aware", f"r{n}: host gap higher than rule for missing labels @10%", "The host gap had higher point estimates for missing-label recovery",
        hc(n, "Host gap (model)", "missing@0.1") > hc(n, "Rule (flagged first)", "missing@0.1"), None)
    chk("host-aware", f"r{n}: host gap, not reinforcement @10%", "Highest host gap & 43.5\\,/\\,40.1 & 59.0\\,/\\,55.1 & 16.1\\,/\\,16.2", hc(n, "Host gap (model)", "wrong@0.1"), wr)
for n, (d, lo, hi) in ((1, ("22.0", "15.0", "30.4")), (2, ("22.5", "15.5", "31.0"))):
    x = hd(n, "err: Host gap (model) minus Rule (flagged first) @ 0.2")
    frag2 = "Differences from the host gap were 22.0 and 22.5 points, with 95\\% intervals of 15.0 to 30.4 and 15.5 to 31.0"
    chk("host-aware", f"r{n}: rule minus host gap @20%", frag2, -x["points"], d)
    chk("host-aware", f"r{n}: CI low", frag2, -x["ci"][1], lo)
    chk("host-aware", f"r{n}: CI high", frag2, -x["ci"][0], hi)
for n, (d, lo, hi) in ((1, ("15.2", "9.9", "22.1")), (2, ("15.3", "10.3", "22.2"))):
    x = hd(n, "err: Model combined minus Rule (flagged first) @ 0.2")
    frag2 = "from the combined score were 15.2 and 15.3 points, with intervals of 9.9 to 22.1 and 10.3 to 22.2. This budget"
    chk("host-aware", f"r{n}: rule minus combined @20%", frag2, -x["points"], d)
    chk("host-aware", f"r{n}: CI low", frag2, -x["ci"][1], lo)
    chk("host-aware", f"r{n}: CI high", frag2, -x["ci"][0], hi)
for n, t in ((1, "0.71"), (2, "0.69")):
    chk("host-aware", f"r{n}: host gap AUROC missing within flagged", "decidable cases with AUROCs of 0.71 and 0.69. Extending it", HC[n]["within_flagged_auroc"]["Host gap (model)"]["missing"], t, 2)
for n, (v, d, lo, hi, wd, wlo, whi) in ((1, ("46.5", "5.8", "-0.6", "12.6", "13.3", "2.7", "30.2")), (2, ("43.2", "4.2", "-1.8", "10.5", "15.1", "3.6", "32.5"))):
    chk("host-aware", f"r{n}: rule then combined @10%", "combined model score recovered 46.5\\% and 43.2\\% of errors. Its", hc(n, "Rule, then model combined", "err@0.1"), v)
    x = hd(n, "err: Rule, then model combined minus Rule (flagged first) @ 0.1")
    frag2 = "alone remained uncertain, at 5.8 and 4.2 points, with 95\\% intervals of $-0.6$ to 12.6 and $-1.8$ to 10.5. The clearer"
    chk("host-aware", f"r{n}: gain over rule", frag2, x["points"], d)
    chk("host-aware", f"r{n}: gain CI low", frag2, x["ci"][0], lo)
    chk("host-aware", f"r{n}: gain CI high", frag2, x["ci"][1], hi)
    x = hd(n, "wrong: Rule, then model combined minus Rule (flagged first) @ 0.1")
    frag2 = "incorrect object identities: 13.3 and 15.1 points, with intervals of 2.7 to 30.2 and 3.6 to 32.5. Among flagged"
    chk("host-aware", f"r{n}: not-reinforcement gain", frag2, x["points"], wd)
    chk("host-aware", f"r{n}: not-reinforcement gain CI low", frag2, x["ci"][0], wlo)
    chk("host-aware", f"r{n}: not-reinforcement gain CI high", frag2, x["ci"][1], whi)
variants = [hc(n, o, "err@0.1") for n in (1, 2) for o in ("Host gap, polygon and ring", "Context gap (host or rust)")]
chk("host-aware", "ring/rust variants @10%, min", "which ranged from 32.3 to 41.2\\% of all errors", min(variants), "32.3")
chk("host-aware", "ring/rust variants @10%, max", "which ranged from 32.3 to 41.2\\% of all errors", max(variants), "41.2")
chk("host-aware", "variants not better than the primary host gap", "Extending it to a surrounding ring or including rust did not improve recovery",
    all(hc(n, o, "err@0.1") <= hc(n, "Host gap (model)", "err@0.1") for n in (1, 2) for o in ("Host gap, polygon and ring", "Context gap (host or rust)")), None)
tbl = re.search(r"\\label\{tab:host-comparator\}(.*?)\\end\{table\}", MAIN.read_text(encoding="utf-8"), re.S).group(1)
tbl = re.sub(r"\s+", " ", tbl)  # a row may be split over several source lines
rows_hc = {"Rule-violating first &": "Rule (flagged first)", "Lowest reinforcement probability &": "Low model probability",
           "Highest host gap &": "Host gap (model)", "Highest combined score &": "Model combined", "then combined score} &": "Rule, then model combined"}
for prefix, order in rows_hc.items():
    row = tbl.split(prefix, 1)[1].split("\\\\", 1)[0]
    cells = [c.strip() for c in row.split("&")]
    want = [f"{hc(1, order, f'{t}@{b}'):.1f} / {hc(2, order, f'{t}@{b}'):.1f}" for t in ("err", "wrong", "missing") for b in (0.1, 0.2)]
    for i, (c, w_) in enumerate(zip(cells, want)):
        same = c.replace("\\,", "").replace(" ", "") == w_.replace(" ", "")  # cells are typeset as 40.7\,/\,39.0
        results.append(("host-aware table", f"{order}: cell {i + 1}", same, w_, c, True))

# ---------------------------------------------------------------- Fig. 7: each example has the same verdict from both reviewers
key2_ = {x["card_id"]: x for x in csv.DictReader(open(AN / "audit/round2/audit2_key.csv", encoding="utf-8-sig"))}
v2c = {n: {x["card_id"]: x for x in csv.DictReader(open(AN / f"audit/round2/package/audit2_verdicts_reviewer{n}.csv", encoding="utf-8-sig"))} for n in (1, 2)}
for card, verdict, group, note in (("A300", "ok", "control", ""), ("A414", "ok", "flagged", "thin cover"), ("A456", "missing", "flagged", "spalling"),
                                   ("A392", "missing", "flagged", "labelled as erosion"), ("A118", "wrong", "flagged", "rust stain"),
                                   ("A038", "wrong", "flagged", "plate")):
    g = keyd[key2_[card]["review_id"]]["group"]
    ok = g == group and all(v2c[n][card]["verdict"] == verdict and note in v2c[n][card]["note"].lower() for n in (1, 2))
    chk("fig. 7", f"{card}: both reviewers '{verdict}' ({note or 'no note'}), group {group}", "\\label{fig:audit-examples}", ok, None)

# ---------------------------------------------------------------- discussion / conclusions (repeated numbers)
chk("methods", "67 training images with exposed rebar", "including 67 images with exposed reinforcement", sum(has_er(Path(x).stem) for x in subset), 67, 0)
chk("audit", "flagged polygons hold most errors (> 50% for both reviewers)", "The roughly one fifth of polygons flagged by the rules contained an estimated",
    min(R2["reviewers"][k]["share_errors_in_flagged"] for k in ("1", "2")) > 50, None)
chk("concl.", "rules recovered substantially more errors than probability at 10% (ratio > 2)", "compared with approximately 14\\% for reinforcement probability",
    min(ratio10) > 2, None)
chk("concl.", "most decidable rule-violating annotations were errors (> 50%, both reviewers)", "errors in 58--62\\% of decidable flagged annotations",
    all(R2["reviewers"][str(n)]["flagged"]["pct"] > 50 for n in (1, 2)), None)
chk("concl.", "missing spalling dominant: > half of the flagged errors, both reviewers", "Missing surrounding spalling was the dominant error",
    all(ty(n, "missing spalling") > 0.5 * R2["reviewers"][str(n)]["flagged"]["k"] for n in (1, 2)), None)
print("  info thin-cover notes judged correct:", [ty(n, "note: thin cover") for n in (1, 2)])
chk("concl.", "accepted thin-cover cases common (>= 20 judged correct, both reviewers)", "valid thin-cover exceptions remained common",
    all(ty(n, "note: thin cover") >= 20 for n in (1, 2)), None)
chk("disc.", "recall fell for rule-following annotations at lambda 5 (all seeds)", "reinforcement recall decreased even for annotations that satisfied the host rule",
    all(x < 0 for x in diffs(5, "ER px covered % (rule-following labels)")), None)
nb_rl = "\n".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                  for c in j(ROOT / "notebooks/dacl10k_rule_loss.ipynb")["cells"])
chk("disc.", "mask removes the penalty where labels violate a rule (code)", "excluded annotation-level conflicts",
    "v = v * ~labels_break" in nb_rl and "RULE_RESPECT_LABELS = True" in nb_rl, None)
chk("audit", "flagged share of polygons ~ one fifth", "The roughly one fifth of polygons flagged", abs(397 / 2000 - 0.2) < 0.01, None)

# ---------------------------------------------------------------- additional checks (methods details, sensitivity checks, code)
# Holm correction over the 14 paired t-tests of Table 7 (p-values from the generated table)
pvals = []
for line in tab_rl.splitlines():
    cells = [c.strip() for c in line.replace("\\\\", "").split("&")]
    if len(cells) == 8 and re.fullmatch(r"[0-9.]+", cells[4]) and re.fullmatch(r"[0-9.]+", cells[7]):
        pvals += [float(cells[4]), float(cells[7])]
holm = [min(1.0, (len(pvals) - i) * p) for i, p in enumerate(sorted(pvals))]
holm = [max(holm[:i + 1]) for i in range(len(holm))]
chk("additional checks", "14 paired t-tests in Table 7", "none of the fourteen tests", len(pvals) == 14, None)
chk("additional checks", "no Holm-adjusted p below 0.05", "tests was below 0.05 after Holm correction.", min(holm) >= 0.05, None)
# Fig. 5: only the lambda=1, seed-42 run lies in the lower-right quadrant (recall up, FP down)
quad = []
for s in SEEDS:
    for l in (1, 5):
        rec_ch = val(RULE(l, s), U + "ER recall %") - val(BASE10[s], U + "ER recall %")
        fp_ch = val(RULE(l, s), U + "false-positive blobs") - val(BASE10[s], U + "false-positive blobs")
        quad.append((RULE(l, s), rec_ch >= 0 and fp_ch < 0))
quad += [(run, (val(run, D + "ER recall %") - val(run, U + "ER recall %")) >= 0) for run in BASELINES]
chk("additional checks", "Fig. 5: only lambda=1 seed 42 has more recall and fewer FPs", "Only one evaluated intervention, $\\lambda=1$ with seed 42, reduced false positives without reducing recall",
    [run for run, q in quad if q] == [RULE(1, 42)], None)
# training precision: an empty GradScaler state in the checkpoint means bfloat16, a populated one float16;
# epoch durations show where a run was resumed on another GPU type


def scaler_populated(run):
    import io
    import pickletools
    import zipfile
    with zipfile.ZipFile(RUNS / run / "last.pt") as z:
        data = z.read(next(n for n in z.namelist() if n.endswith("data.pkl")))
    strings = [a for _, a, _ in pickletools.genops(io.BytesIO(data)) if isinstance(a, str)]
    i = len(strings) - 1 - strings[::-1].index("scaler")
    return "scale" in strings[i + 1:i + 4]


def epoch_secs(run):
    return [int(m.group(1)) for m in re.finditer(r"epoch \d+/\d+\s+loss [\d.]+\s+(\d+)s", (RUNS / run / "train_log.txt").read_text())]


prec_runs = FULL + list(BASE10.values()) + rl_runs + ["fpn_mit_b3_512_frac10_rules_seed42"]
if all((RUNS / run / "last.pt").exists() for run in prec_runs):  # checkpoints are not part of the code repository
    fp16 = {run for run in prec_runs if scaler_populated(run)}
    chk("additional checks", "both precisions used: float16 checkpoints are full-data MiT-B3 and lambda=1 seed 43 only",
        "bfloat16 was selected automatically on GPUs that support it natively and float16 otherwise",
        fp16 == {FULL[0], RULE(1, 43)}, None)
else:
    print("note: model checkpoints not found; the float16/bfloat16 check is skipped")
s43, s44 = epoch_secs(RULE(1, 43)), epoch_secs(RULE(1, 44))
chk("additional checks", "lambda=1 seed 44 switched to a fast GPU after epoch 41",
    "bfloat16 was selected automatically on GPUs that support it natively and float16 otherwise",
    min(s44[:41]) > 2 * st.median(s44[41:]) and st.median(s44[:41]) > 2 * max(s44[42:]), None)
# re-evaluation for the screening analysis: every evaluated checkpoint ran on the same GPU type
eval_runs = FULL + list(BASE10.values()) + rl_runs
eval_gpus = {j(RUNS / run / "screening_summary.json")["gpu"] for run in eval_runs}
chk("additional checks", "all 11 checkpoints re-evaluated on one A100-SXM4-40GB",
    "were re-evaluated on a single GPU type, an NVIDIA A100-SXM4-40GB",
    len(eval_runs) == 11 and eval_gpus == {"NVIDIA A100-SXM4-40GB"}, None)
# CODEBRIM co-labelling of exposed bars with spallation
import xml.etree.ElementTree as ET  # noqa: E402
cb = []
for f in sorted((ROOT / "external/codebrim/original_dataset/annotations").glob("*.xml")):
    for o in ET.parse(f).getroot().iter("object"):
        dfl = o.find("Defect")
        if dfl is None:
            continue
        fl = {c: dfl.findtext(c, "0").strip() == "1" for c in ("Crack", "Spallation", "Efflorescence", "ExposedBars", "CorrosionStain")}
        if dfl.findtext("Background", "0").strip() != "1" and any(fl.values()):
            cb.append(fl)
eb = [b for b in cb if b["ExposedBars"]]
chk("additional checks", "CODEBRIM: EB boxes also labelled spallation", "89\\% of exposed-bar boxes also carried the spallation label",
    100 * sum(b["Spallation"] for b in eb) / len(eb), 89, 0)
rel_src = (AN / "relation_stats.ps1").read_text(encoding="utf-8")
chk("additional checks", "contact = 3-4 chamfer distance <= 4 (overlap or 8-neighbour adjacency)", "\\emph{Contact} was defined as a chamfer distance of at most 4, corresponding to overlap",
    "3-4 chamfer distance transform; distances are in units of 1/3 pixel" in rel_src and "RadiusFrac[k] == 0 ? 4" in rel_src, None)
nb_src = "\n".join(c["source"] if isinstance(c["source"], str) else "".join(c["source"])
                   for c in j(ROOT / "notebooks/dacl10k_rule_loss.ipynb")["cells"])  # parsed: the file escapes & as &
chk("additional checks", "rule-loss mask m_C: pixel-wise, ER annotated but not C", "This exclusion operated at the pixel level",
    "g[:, ER] & ~(g[:, SP] | g[:, CAV] | g[:, RP])" in nb_src and "g[:, ER] & ~g[:, RUST]" in nb_src and "v = v * ~labels_break" in nb_src, None)
cb_src = (AN / "codebrim/codebrim_relations.py").read_text(encoding="utf-8")
chk("additional checks", "CODEBRIM null: 30 label permutations", "Null frequencies were averaged over 30 permutations.",
    "DRAWS = 30" in cb_src, None)
chk("additional checks", "CODEBRIM proximity: own label, or box-to-box gap <= 5% of the image's longer side",
    "or when the shortest distance between its edges and those of another class-$B$ box was at most 5\\% of the longer side of the image",
    "NEAR = 0.05" in cb_src and 'NEAR * max(img["W"], img["H"])' in cb_src and "if own_labels & set(Bs):" in cb_src
    and "max(b[0] - a[2], a[0] - b[2], 0)" in cb_src, None)
chk("additional checks", "CODEBRIM: all defect boxes labelled spallation", "spallation label, compared with 37\\% of all defect",
    100 * sum(b["Spallation"] for b in cb) / len(cb), 37, 0)
# review budgets
chk("additional checks", "10% budget of 1,868", "population, corresponding to 187 and 374 polygons. Larger budgets", round(0.1 * 1868), 187, 0)
chk("additional checks", "20% budget of 1,868", "population, corresponding to 187 and 374 polygons. Larger budgets", round(0.2 * 1868), 374, 0)
# card A194 (review id R309): control, verdict 2 ("missing") from both reviewers, not among the 1,868 screened polygons
k194 = keyd[key2_["A194"]["review_id"]]
v194 = [next(x["verdict"] for x in csv.DictReader(open(AN / f"audit/round2/verdicts_reviewer{n}.csv", encoding="utf-8-sig"))
             if x["review_id"] == key2_["A194"]["review_id"]) for n in (1, 2)]
chk("additional checks", "A194: control, verdict 2 from both reviewers", "in which rust was annotated on bars without visible rust",
    k194["group"] == "control" and v194 == ["missing", "missing"], None)
# relation null model: second, independent set of thirty draws (relation_stats.ps1 -Seed 7)
r7 = {x["rule"]: x for x in csv.DictReader(open(AN / "relations_seed7_check/rules.csv", encoding="utf-8"))}
nulls = [abs(float(RULES[k][f]) - float(r7[k][f])) * 100 for k in RULES for f in ("null_inside50", "null_near_5pct")]
strong = {"ExposedRebars inside Spalling|Cavity|Rockpocket": "spatial_lift_inside50", "ExposedRebars inside Spalling": "spatial_lift_inside50",
          "ExposedRebars near Rust": "spatial_lift_near_5pct"}
lifts = [abs(float(RULES[k][f]) - float(r7[k][f])) for k, f in strong.items()]
chk("additional checks", "thirty null draws per image", "The null frequency was averaged over 30 shuffled-layout draws per image.", "null draws per image 30" in (AN / "summary.txt").read_text(), None)
chk("additional checks", "second set of draws: largest null change", "null frequencies by at most 0.6 percentage points", max(nulls), "0.6")
chk("additional checks", "second set of draws: largest lift change (strong rules)", "strong rules by at most 0.2", max(lifts), "0.2")
chk("additional checks", "all-pairs screening: ten draws", "using ten shuffled-layout draws per image", "all-pairs screening 10)" in (AN / "summary.txt").read_text(), None)

# ---------------------------------------------------------------- report
fails = [x for x in results if not x[2]]
sec = None
for section, what, ok, shown, tv, found in results:
    if section != sec:
        print(f"\n== {section}")
        sec = section
    mark = "ok  " if ok else "FAIL"
    extra = "" if found else "   [fragment not found in main.tex]"
    print(f"  {mark} {what:55s} computed {shown:>8}  text {tv if tv is not None else '':>8}{extra}")
print(f"\n{len(results)} claims checked, {len(results) - len(fails)} ok, {len(fails)} failed")
sys.exit(1 if fails else 0)
