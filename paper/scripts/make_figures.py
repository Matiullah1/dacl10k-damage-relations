"""Builds every figure (figures/*.pdf) and generated table (tables/*.tex) of the paper from the result files,
so no number is typed by hand. Run from anywhere:  python -I make_figures.py
Inputs: ../../analysis/{rules.csv,class_stats.csv,summary.txt,runs_summary.csv}, ../../runs/*/{metrics.json,train_log.txt}
"""
import csv
import json
import re
import statistics as st
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from scipy import stats

PAPER = Path(__file__).resolve().parents[1]
ROOT = PAPER.parent
ANALYSIS, RUNS = ROOT / "analysis", ROOT / "runs"
FIG, TAB = PAPER / "figures", PAPER / "tables"
FIG.mkdir(exist_ok=True)
TAB.mkdir(exist_ok=True)

# reference palette (first three slots validate all-pairs) + chrome
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
GRAY, INK, INK2, GRID, AXIS = "#898781", "#0b0b0b", "#52514e", "#e1e0d9", "#c3c2b7"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8.5, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "axes.edgecolor": AXIS, "axes.linewidth": 0.6, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
})

SEEDS = (42, 43, 44)
BASE10 = {42: "fpn_mit_b3_512_frac10", 43: "fpn_mit_b3_512_frac10_baseline_seed43", 44: "fpn_mit_b3_512_frac10_baseline_seed44"}
RULE = lambda lam, s: f"fpn_mit_b3_512_frac10_rulesv2_lam{lam}_seed{s}"
FULL = {"MiT-B3": "fpn_mit_b3_512", "ResNeXt-50": "fpn_resnext50_32x4d_512"}
# repeat of the seed-42 baseline, epochs 1-20 only, run to log the pixel ratio for Fig. 5 (no checkpoint, no evaluation)
REPEAT42 = ROOT / "repeat_runs" / "fpn_mit_b3_512_frac10_baseline_seed42_ratio_repeat"


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


summary = {r["run"]: r for r in read_csv(ANALYSIS / "runs_summary.csv")}
val = lambda run, key: float(summary[run][key])
metrics = {d.name: json.loads((d / "metrics.json").read_text()) for d in RUNS.iterdir() if (d / "metrics.json").exists()}
LABELS_OUTSIDE = metrics["fpn_mit_b3_512"]["rule_checks"][0]["labels_violated_pct"]
LABELS_NORUST = metrics["fpn_mit_b3_512"]["rule_checks"][1]["labels_violated_pct"]
mean_sd = lambda xs: (st.mean(xs), st.stdev(xs))
pm = lambda xs, nd=1: f"{st.mean(xs):.{nd}f} $\\pm$ {st.stdev(xs):.{nd}f}"
numbers = []  # key numbers printed for writing


def save(fig, name):
    fig.savefig(FIG / f"{name}.pdf")
    fig.savefig(FIG / f"{name}.png", dpi=200)
    plt.close(fig)


# ------------------------------------------------------------------ Fig. 1: study framework
# Box texts of the framework: (title, bullet columns, shaded result or None); input boxes: (title, bullets, arrow label).
# The figure shows the study design only; results are given in the text.
OVERVIEW_INPUTS = [
    ("Engineering knowledge", ["Corrosion → spalling → exposed rebar", "Water → efflorescence, wet spots"], "candidate rules"),
    ("dacl10k", ["9,920 bridge photographs", "19 overlapping classes"], "training labels"),
    ("CODEBRIM", ["1,022 images, 5,181 boxes", "Independent dataset"], "external check"),
]
OVERVIEW_STEPS = {
    1: ("Relations in the annotations",
        [["Is damage A inside or near damage B?"], ["Compared with shuffled layouts"], ["Repeated on CODEBRIM"]], None),
    2: ("Baseline models: do predictions follow the rules?",
        [["Transformer and CNN trained on full data"], ["Transformer also trained on a 10% subset"]], None),
    3: ("Rules in training", [["Rule penalty in the loss", "Two weights, three seeds"]], None),
    4: ("Rules after prediction", [["Delete or flag violations", "Compared with confidence"]], None),
    5: ("Annotation audit", [["Two engineers, 497 labels", "Compared with model scores"]], None),
}
OVERVIEW_RULES = ["Two rules used in steps 2–5",
                  "Host rule: exposed rebar inside spalling, cavity or rock pocket",
                  "Rust rule: rust on or near exposed rebar"]
OVERVIEW_USES = "Three uses of the rules"
OVERVIEW_CONCLUSION = "Synthesis: where engineering relations add value"


def fig_overview():
    from matplotlib.font_manager import FontProperties
    from matplotlib.patches import Rectangle
    from matplotlib.textpath import TextPath
    W = 6.6
    upi = 100 / W                                 # drawing units per inch (the figure is 100 units wide)
    FS, FT = 6.6, 7.2                             # body and heading font sizes (pt)
    LH = FS * 1.32 / 72 * upi                     # line height
    CW = FS * 0.53 / 72 * upi                     # mean character width, for wrapping
    PAD, HDR, GAP = 1.0, FT * 1.75 / 72 * upi, 2.4
    TINT, PALE, RULE_FILL = "#e9f1fb", "#f6f5f1", "#fdeee6"
    full, third = 99.0, (99.0 - 2 * GAP) / 3
    xs = [0.5, 0.5 + third + GAP, 0.5 + 2 * (third + GAP)]

    LEAD = "Result:"                              # bold lead-in of the shaded line; its width in drawing units
    LEADW = TextPath((0, 0), LEAD, size=FS, prop=FontProperties(weight="bold")).get_extents().width / 72 * upi + 0.9

    def lines_of(text, width, first=None):  # greedy wrap at spaces only; the first line may be shorter
        out, cur = [], ""
        for word in text.split(" "):
            if cur and (len(cur) + 1 + len(word)) * CW > (first if first and not out else width):
                out.append(cur)
                cur = word
            else:
                cur = f"{cur} {word}" if cur else word
        return out + [cur]

    def wrap(lines, width):
        return [("bullet" if i == 0 else "cont", t) for ln in lines for i, t in enumerate(lines_of(ln, width - 1.3))]

    def layout(w, columns, finding):
        colw = (w - 2 * PAD) / len(columns)
        body = [wrap(c, colw - (PAD if len(columns) > 1 else 0)) for c in columns]
        fl = lines_of(finding, w - 2 * PAD - 0.8, first=w - 2 * PAD - 0.8 - LEADW) if finding else []
        h = HDR + PAD * 0.7 + max(len(b) for b in body) * LH + PAD * 0.5 + (len(fl) * LH + 2.2 * PAD if fl else 0)
        return body, fl, colw, h

    steps = {k: layout(full if k <= 2 else third, cols, fin) for k, (_, cols, fin) in OVERVIEW_STEPS.items()}
    inputs = [layout(third, [lines], None) for _, lines, _ in OVERVIEW_INPUTS]
    h_in = max(l[3] for l in inputs)
    h_low = max(steps[k][3] for k in (3, 4, 5))
    h_rule = len(OVERVIEW_RULES) * LH + 1.6 * PAD
    h_conc = (OVERVIEW_CONCLUSION.count("\n") + 1) * LH + 1.6 * PAD
    gaps = [5.0, 2.6, 4.2, 6.6, 4.0]
    H = 0.4 + h_in + gaps[0] + steps[1][3] + gaps[1] + h_rule + gaps[2] + steps[2][3] + gaps[3] + h_low + gaps[4] + h_conc + 0.4

    fig = plt.figure(figsize=(W, H / upi))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_axis_off()
    ax.set_xlim(0, 100)
    ax.set_ylim(0, H)

    def arrow(x0, y0, x1, y1):
        ax.annotate("", xy=(x1, y1), xytext=(x0, y0),
                    arrowprops=dict(arrowstyle="-|>", color=INK2, lw=0.7, mutation_scale=7, shrinkA=0, shrinkB=0))

    def box(x, top, w, h, title, layout_, color, num=None):
        body, fl, colw, _ = layout_
        ax.add_patch(FancyBboxPatch((x, top - h), w, h, boxstyle="round,pad=0,rounding_size=0.9",
                                    facecolor="white", edgecolor=color, linewidth=0.7, zorder=1))
        ax.add_patch(FancyBboxPatch((x, top - HDR), w, HDR, boxstyle="round,pad=0,rounding_size=0.9",
                                    facecolor=color, edgecolor=color, linewidth=0.7, zorder=2))
        ax.add_patch(Rectangle((x, top - HDR), w, HDR / 2, facecolor=color, edgecolor=color, linewidth=0.7, zorder=2))
        ax.text(x + PAD, top - HDR / 2, (f"{num}   " if num else "") + title, ha="left", va="center", fontsize=FT,
                color="white", weight="bold", zorder=3)
        for j, col in enumerate(body):
            cx, y = x + PAD + j * colw, top - HDR - PAD * 0.7 - LH / 2
            for kind, t in col:
                if kind == "bullet":
                    ax.text(cx, y, "•", ha="left", va="center", fontsize=FS, color=color, zorder=3)
                ax.text(cx + 1.3, y, t, ha="left", va="center", fontsize=FS, color=INK, zorder=3)
                y -= LH
        if fl:
            fh = len(fl) * LH + 1.2 * PAD
            ax.add_patch(FancyBboxPatch((x + 0.7, top - h + 0.7), w - 1.4, fh, boxstyle="round,pad=0,rounding_size=0.6",
                                        facecolor=TINT, edgecolor="none", zorder=2))
            y = top - h + 0.7 + fh - 0.6 * PAD - LH / 2
            ax.text(x + PAD + 0.4, y, LEAD, ha="left", va="center", fontsize=FS, color=color, weight="bold", zorder=3)
            for i, t in enumerate(fl):
                ax.text(x + PAD + 0.4 + (LEADW if i == 0 else 0), y, t, ha="left", va="center", fontsize=FS, color=INK, zorder=3)
                y -= LH

    # data and knowledge
    top = H - 0.4
    for x, (title, _, label), lay in zip(xs, OVERVIEW_INPUTS, inputs):
        box(x, top, third, h_in, title, lay, INK2)
        arrow(x + third / 2, top - h_in, x + third / 2, top - h_in - gaps[0])
        ax.text(x + third / 2 + 0.8, top - h_in - gaps[0] / 2, label, ha="left", va="center", fontsize=FS, color=INK2, style="italic")
    top -= h_in + gaps[0]
    # step 1, rule set, step 2
    box(0.5, top, full, steps[1][3], OVERVIEW_STEPS[1][0], steps[1], BLUE, 1)
    top -= steps[1][3]
    arrow(50, top, 50, top - gaps[1])
    top -= gaps[1]
    rw = 64
    ax.add_patch(FancyBboxPatch((50 - rw / 2, top - h_rule), rw, h_rule, boxstyle="round,pad=0,rounding_size=0.9",
                                facecolor=RULE_FILL, edgecolor=ORANGE, linewidth=0.9))
    for i, t in enumerate(OVERVIEW_RULES):
        ax.text(50, top - 0.8 * PAD - LH / 2 - i * LH, t, ha="center", va="center", fontsize=FT if i == 0 else FS,
                color=INK, weight="bold" if i == 0 else "normal")
    top -= h_rule
    arrow(50, top, 50, top - gaps[2])
    top -= gaps[2]
    box(0.5, top, full, steps[2][3], OVERVIEW_STEPS[2][0], steps[2], BLUE, 2)
    top -= steps[2][3]
    # bus to the three uses
    ybus = top - gaps[3] * 0.42
    ax.plot([50, 50], [top, ybus], color=INK2, lw=0.7)
    ax.plot([xs[0] + third / 2, xs[2] + third / 2], [ybus, ybus], color=INK2, lw=0.7)
    for x in xs:
        arrow(x + third / 2, ybus, x + third / 2, top - gaps[3])
    ax.text(50.8, top - gaps[3] * 0.21, OVERVIEW_USES, ha="left", va="center", fontsize=FS, color=INK2, style="italic")
    top -= gaps[3]
    for x, k in zip(xs, (3, 4, 5)):
        box(x, top, third, h_low, OVERVIEW_STEPS[k][0], steps[k], BLUE, k)
        arrow(x + third / 2, top - h_low, x + third / 2, top - h_low - gaps[4])
    top -= h_low + gaps[4]
    # conclusion
    ax.add_patch(FancyBboxPatch((0.5, top - h_conc), full, h_conc, boxstyle="round,pad=0,rounding_size=0.9",
                                facecolor=PALE, edgecolor=INK2, linewidth=0.7))
    ax.text(50, top - h_conc / 2, OVERVIEW_CONCLUSION, ha="center", va="center", fontsize=FS + 0.3, color=INK)
    save(fig, "fig1_overview")


# ------------------------------------------------------------------ Fig. 2 + Table: candidate rules
RULE_NAMES = {
    "ExposedRebars inside Spalling|Cavity|Rockpocket": "Exposed rebar inside spalling/cavity/rock pocket",
    "ExposedRebars inside Spalling": "Exposed rebar inside spalling",
    "ExposedRebars near Rust": "Exposed rebar near rust",
    "Efflorescence near Crack|ACrack|Wetspot|EJoint|Drainage|JTape": "Efflorescence near a water path",
    "Efflorescence near Crack|ACrack": "Efflorescence near cracks",
    "Efflorescence near Wetspot": "Efflorescence near wet spots",
    "Wetspot near Crack|ACrack|EJoint|Drainage|JTape": "Wet spot near a water source",
    "Rust near ExposedRebars|Bearing|PEquipment|Drainage|EJoint": "Rust near a steel element",
    "Spalling near ExposedRebars": "Spalling near exposed rebar",
    "Spalling near Rust": "Spalling near rust",
}


def rules_data():
    out = []
    for r in read_csv(ANALYSIS / "rules.csv"):
        inside = " inside " in r["rule"]
        hold = float(r["inside50"] if inside else r["near_5pct"]) * 100
        obs = float(r["cond_inside50"] if inside else r["cond_near_5pct"]) * 100
        null = float(r["null_inside50"] if inside else r["null_near_5pct"]) * 100
        lift = float(r["spatial_lift_inside50"] if inside else r["spatial_lift_near_5pct"])
        out.append(dict(name=RULE_NAMES[r["rule"]], kind="inside" if inside else "near", n=int(r["A_regions"]),
                        copresent=100 * int(r["A_regions_with_B_in_image"]) / int(r["A_regions"]),
                        hold=hold, obs=obs, null=null, lift=lift, strong=hold >= 70 and lift >= 1.5))
    return out


def fig_relations(rows):
    rows = sorted(rows, key=lambda r: r["lift"])
    fig, ax = plt.subplots(figsize=(6.6, 3.2))
    y = range(len(rows))
    h = 0.36
    ax.barh([i + h / 2 for i in y], [r["obs"] for r in rows], height=h, color=BLUE, label="Observed (B present in image)")
    ax.barh([i - h / 2 for i in y], [r["null"] for r in rows], height=h, color=GRAY, alpha=0.75, label="Shuffled-layout null")
    for i, r in zip(y, rows):
        ax.text(max(r["obs"], r["null"]) + 1.5, i, f"×{r['lift']:.2f}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(list(y), [r["name"] for r in rows])
    ax.set_xlim(0, 112)
    ax.set_xlabel("Regions of class A satisfying the rule (%)")
    ax.grid(axis="y", visible=False)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=2, frameon=False)   # below the axis: never covers a bar label
    save(fig, "fig2_relations")


def table_rules(rows):
    lines = []
    for r in rows:
        name = r["name"] + (" $^\\ast$" if r["strong"] else "")
        lines.append(f"{name} & {r['kind']} & {r['n']:,} & {r['copresent']:.1f} & {r['hold']:.1f} & {r['obs']:.1f} & "
                     f"{r['null']:.1f} & {r['lift']:.2f} \\\\")
    (TAB / "tab_rules.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


MINED_INSIDE = r"^\s+(\w+)\s+inside (\w+)\s+([\d.]+)% of A regions\s+\(co-present\s+([\d.]+)% vs null\s+([\d.]+)%, lift ([\d.]+)\)"
MINED_TOUCH = r"^\s+(\w+)\s+touches (\w+)\s+co-present\s+([\d.]+)% vs null\s+([\d.]+)%\s+lift ([\d.]+)\s+\(of all A regions: ([\d.]+)%\)"


def mined_rows(path):
    text = path.read_text(encoding="utf-8")
    return re.findall(MINED_INSIDE, text, re.M), re.findall(MINED_TOUCH, text, re.M)


def table_mined():
    inside, touch = mined_rows(ANALYSIS / "summary.txt")
    # stability check: a second, independent set of null draws (relation_stats.ps1 -Seed 7); rows that do not reach the
    # lift threshold there are marked with a dagger
    check = ANALYSIS / "relations_seed7_check" / "summary.txt"
    ci, ct = mined_rows(check) if check.exists() else ([], [])
    ok_i = {(a, b) for a, b, *_, lift in ci if float(lift) >= 2}
    ok_t = {(a, b) for a, b, _, _, lift, _ in ct if float(lift) >= 1.5}
    mark = lambda stable: "" if stable or not check.exists() else "$^{\\dagger}$"
    lines = []
    for a, b, all_a, co, null, lift in inside:
        if float(lift) >= 2:
            lines.append(f"\\texttt{{{a}}} inside \\texttt{{{b}}}{mark((a, b) in ok_i)} & {float(all_a):.1f} & {float(co):.1f} & {float(null):.1f} & {float(lift):.2f} \\\\")
    for a, b, co, null, lift, all_a in touch:
        if float(lift) >= 1.5:
            lines.append(f"\\texttt{{{a}}} touches \\texttt{{{b}}}{mark((a, b) in ok_t)} & {float(all_a):.1f} & {float(co):.1f} & {float(null):.1f} & {float(lift):.2f} \\\\")
    (TAB / "tab_mined.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ Table: classes
CLASS_NAMES = {"Crack": "Crack", "ACrack": "Alligator crack", "Wetspot": "Wet spot", "Efflorescence": "Efflorescence",
               "Rust": "Rust", "Rockpocket": "Rock pocket", "Hollowareas": "Hollow area", "Cavity": "Cavity",
               "Spalling": "Spalling", "Graffiti": "Graffiti", "Weathering": "Weathering",
               "Restformwork": "Formwork residue", "ExposedRebars": "Exposed rebar", "Bearing": "Bearing",
               "EJoint": "Expansion joint", "Drainage": "Drainage", "PEquipment": "Protective equipment",
               "JTape": "Joint tape", "WConccor": "Washout/concrete corrosion"}


def table_classes():
    lines = []
    for r in read_csv(ANALYSIS / "class_stats.csv"):
        c = r["class"]
        seg = 100 * metrics[FULL["MiT-B3"]]["per_class_iou"][c]
        cnn = 100 * metrics[FULL["ResNeXt-50"]]["per_class_iou"][c]
        low = [100 * metrics[BASE10[s]]["per_class_iou"][c] for s in SEEDS]
        lines.append(f"{CLASS_NAMES[c]} (\\texttt{{{c}}}) & {int(r['train_images_with_class']):,} & {int(r['regions']):,} & "
                     f"{100 * float(r['mean_pixel_coverage']):.2f} & {seg:.1f} & {cnn:.1f} & {pm(low)} \\\\")
    miou = lambda run: 100 * metrics[run]["val_mIoU"]
    lines.append("\\midrule")
    lines.append(f"Mean (mIoU) & & & & {miou(FULL['MiT-B3']):.1f} & {miou(FULL['ResNeXt-50']):.1f} & "
                 f"{pm([miou(BASE10[s]) for s in SEEDS])} \\\\")
    (TAB / "tab_classes.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ Fig. 3 + Table: models vs labels
def fig_consistency():
    low = [val(BASE10[s], "ER outside host %") for s in SEEDS]
    bars = [("Annotations (labels)", LABELS_OUTSIDE, None, GRAY),
            ("MiT-B3, 10% of training data (3 seeds)", st.mean(low), low, BLUE),
            ("MiT-B3, all training data", val(FULL["MiT-B3"], "ER outside host %"), None, BLUE),
            ("ResNeXt-50, all training data", val(FULL["ResNeXt-50"], "ER outside host %"), None, BLUE)]
    fig, ax = plt.subplots(figsize=(5.2, 1.9))
    for i, (name, v, pts, col) in enumerate(reversed(bars)):
        ax.barh(i, v, height=0.55, color=col)
        if pts:
            ax.errorbar(v, i, xerr=st.stdev(pts), color=INK, lw=0.8, capsize=2.5)
            ax.scatter(pts, [i] * 3, s=9, color="white", edgecolor=INK, linewidth=0.6, zorder=3)
        ax.text(v + (st.stdev(pts) if pts else 0) + 0.5, i, f"{v:.1f}%", va="center", fontsize=7.5, color=INK)
    ax.set_yticks(range(len(bars)), [b[0] for b in reversed(bars)])
    ax.set_xlabel("Exposed-rebar regions not inside spalling/cavity/rock pocket (%)")
    ax.set_xlim(0, 24)
    ax.grid(axis="y", visible=False)
    save(fig, "fig3_consistency")
    numbers.append(f"consistency: labels {LABELS_OUTSIDE:.1f}, seg10 {pm(low)}, segfull {bars[2][1]:.1f}, cnn {bars[3][1]:.1f}")


def table_consistency():
    rows = [("MiT-B3", "100\\%", "42", [FULL["MiT-B3"]]),
            ("ResNeXt-50", "100\\%", "42", [FULL["ResNeXt-50"]]),
            ("MiT-B3", "10\\%", "42--44", [BASE10[s] for s in SEEDS])]
    keys = ["mIoU", "IoU ExposedRebars", "ER outside host %", "ER no rust near %",
            "ER found % (rule-following labels)", "ER found % (rule-breaking labels)"]
    lines = [f"Annotations & -- & -- & -- & -- & {LABELS_OUTSIDE:.1f} & {LABELS_NORUST:.1f} & -- & -- \\\\", "\\midrule"]
    for enc, frac, seeds, runs in rows:
        cells = []
        for k in keys:
            xs = [val(r, k) for r in runs]
            cells.append(pm(xs) if len(xs) > 1 else f"{xs[0]:.1f}")
        lines.append(f"{enc} & {frac} & {seeds} & " + " & ".join(cells) + " \\\\")
    (TAB / "tab_consistency.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


# ------------------------------------------------------------------ Fig. 4 + Table: rule loss (3 seeds)
RL_KEYS = [("ER outside host %", "Exposed rebar outside host (\\%)"), ("ER no rust near %", "Exposed rebar without rust nearby (\\%)"),
           ("IoU ExposedRebars", "Exposed-rebar IoU (\\%)"), ("ER px covered % (rule-following labels)", "Pixel recall, rule-following labels (\\%)"),
           ("ER px covered % (rule-breaking labels)", "Pixel recall, rule-breaking labels (\\%)"),
           ("ER false-positive blobs", "False-positive exposed-rebar regions"), ("mIoU", "mIoU (\\%)")]


def table_ruleloss():
    lines = []
    for k, label in RL_KEYS:
        b = [val(BASE10[s], k) for s in SEEDS]
        cells = [pm(b)]
        for lam in (1, 5):
            r = [val(RULE(lam, s), k) for s in SEEDS]
            d = [x - y for x, y in zip(r, b)]
            p = stats.ttest_1samp(d, 0.0).pvalue
            same = all(x < 0 for x in d) or all(x > 0 for x in d)
            cells += [pm(r), f"${st.mean(d):+.1f}{'^{\\dagger}' if same else ''}$", f"{p:.3f}"]
            numbers.append(f"ruleloss lam{lam} {k}: base {pm(b)} rule {pm(r)} diff {st.mean(d):+.2f} p {p:.3f} same {same} per-seed {[round(x, 2) for x in d]}")
        lines.append(label + " & " + " & ".join(cells) + " \\\\")
    (TAB / "tab_ruleloss.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def fig_ruleloss():
    panels = [("ER outside host %", "(a) Rule-violating predictions", "Outside host (%)"),
              ("IoU ExposedRebars", "(b) Exposed-rebar IoU", "IoU (%)"),
              ("ER px covered % (rule-following labels)", "(c) Recall of rule-following labels", "Pixel recall (%)")]
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.05))
    for ax, (k, title, ylab) in zip(axes, panels):
        groups = [[val(BASE10[s], k) for s in SEEDS], [val(RULE(1, s), k) for s in SEEDS], [val(RULE(5, s), k) for s in SEEDS]]
        for x, g in enumerate(groups):
            ax.scatter([x] * 3, g, s=10, color=GRAY, alpha=0.7, zorder=2)
            m, sd = mean_sd(g)
            ax.errorbar(x, m, yerr=sd, fmt="o", color=BLUE, ms=5, lw=1, capsize=3, zorder=3)
        ax.plot(range(3), [st.mean(g) for g in groups], color=BLUE, lw=1, alpha=0.6, zorder=1)
        ax.set_xticks(range(3), ["0\n(baseline)", "1", "5"])
        ax.set_xlim(-0.5, 2.5)
        ax.set_xlabel("Rule-loss weight λ")
        ax.set_ylabel(ylab)
        ax.set_title(title, loc="left")
        ax.grid(axis="x", visible=False)
    fig.tight_layout(w_pad=1.2)
    save(fig, "fig4_ruleloss")


# ------------------------------------------------------------------ Fig. 5 + Table: rules after prediction
def posthoc_points():
    pts = {"Rules after prediction (delete)": [], "Rule loss λ = 1": [], "Rule loss λ = 5": []}
    U, D = "post unfiltered: ", "post drop rule-breaking regions: "
    for run in list(BASE10.values()) + list(FULL.values()):
        pts["Rules after prediction (delete)"].append(
            (val(run, D + "ER recall %") - val(run, U + "ER recall %"),
             100 * (val(run, D + "false-positive blobs") / val(run, U + "false-positive blobs") - 1)))
    for lam in (1, 5):
        for s in SEEDS:
            b, r = BASE10[s], RULE(lam, s)
            pts[f"Rule loss λ = {lam}"].append((val(r, U + "ER recall %") - val(b, U + "ER recall %"),
                                                     100 * (val(r, U + "false-positive blobs") / val(b, U + "false-positive blobs") - 1)))
    return pts


def fig_tradeoff():
    pts = posthoc_points()
    style = {"Rules after prediction (delete)": (BLUE, "o"), "Rule loss λ = 1": (AQUA, "^"), "Rule loss λ = 5": (ORANGE, "s")}
    fig, ax = plt.subplots(figsize=(4.4, 2.9))
    ax.axhline(0, color=AXIS, lw=0.8, zorder=1)
    ax.axvline(0, color=AXIS, lw=0.8, zorder=1)
    for name, xy in pts.items():
        col, mk = style[name]
        ax.scatter([p[0] for p in xy], [p[1] for p in xy], s=34, color=col, marker=mk, edgecolor="white", linewidth=1.2,
                   label=name, zorder=3)
        numbers.append(f"tradeoff {name}: " + ", ".join(f"({x:+.2f} pp, {y:+.1f}%)" for x, y in xy))
    ax.set_xlabel("Change in exposed-rebar pixel recall (percentage points)")
    ax.set_ylabel("Change in false-positive regions (%)")
    ax.set_ylim(-36, 18)
    ax.set_xlim(-5.2, 1.4)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, handletextpad=0.2, columnspacing=1.0)
    save(fig, "fig5_tradeoff")


def table_posthoc():
    U = {"unfiltered": "post unfiltered: ", "delete rule-breaking regions": "post drop rule-breaking regions: ",
         "keep pixels inside host": "post keep pixels inside host: "}
    runs = [("MiT-B3, 100\\%", FULL["MiT-B3"])] + [(f"MiT-B3, 10\\%, seed {s}", BASE10[s]) for s in SEEDS] \
        + [("ResNeXt-50, 100\\%", FULL["ResNeXt-50"])]
    lines = []
    for i, (label, run) in enumerate(runs):
        for j, (vname, pre) in enumerate(U.items()):
            first = f"\\multirow{{3}}{{*}}{{{label}}}" if j == 0 else ""
            lines.append(f"{first} & {vname} & {val(run, pre + 'ER IoU %'):.1f} & {val(run, pre + 'ER precision %'):.1f} & "
                         f"{val(run, pre + 'ER recall %'):.1f} & {int(val(run, pre + 'false-positive blobs'))} \\\\")
        if i < len(runs) - 1:
            lines.append("\\midrule")
    (TAB / "tab_posthoc.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def warning_sign():
    fp = n = vfp = vn = 0
    for run in list(BASE10.values()) + list(FULL.values()):
        rows = read_csv(RUNS / run / "er_blobs_model.csv")
        fp += sum(r["overlaps_true_er"] == "False" for r in rows)
        n += len(rows)
        v = [r for r in rows if r["inside_host"] == "False"]
        vfp += sum(r["overlaps_true_er"] == "False" for r in v)
        vn += len(v)
    numbers.append(f"warning sign (5 baseline runs): FP overall {100 * fp / n:.1f}% ({fp}/{n}); among rule-breaking "
                   f"{100 * vfp / vn:.1f}% ({vfp}/{vn}); ratio {(vfp / vn) / (fp / n):.2f}; flagged share {100 * vn / n:.1f}% "
                   f"catching {100 * vfp / fp:.1f}% of FPs")


# ------------------------------------------------------------------ Fig. 6: early suppression (collapse monitor)
def fig_monitor():
    def ratio(run):
        out = []
        for line in ((run if isinstance(run, Path) else RUNS / run) / "train_log.txt").read_text().splitlines():
            m = re.search(r"pred/label ([0-9.]+)", line)
            out.append(float(m.group(1)) if m else None)
        return out
    # one panel per training condition, so every line can be identified; line colour = training seed (same in all panels)
    panels = [("(a) Baseline", {42: REPEAT42, 43: BASE10[43], 44: BASE10[44]}),
              ("(b) Rule loss, λ = 1", {s: RULE(1, s) for s in SEEDS}),
              ("(c) Rule loss, λ = 5", {s: RULE(5, s) for s in SEEDS})]
    seed_col = {42: BLUE, 43: ORANGE, 44: AQUA}
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.05), sharey=True)
    epochs = list(range(2, 21))
    for ax, (title, runs) in zip(axes, panels):
        ax.axhline(1, color=AXIS, lw=0.8, zorder=1)
        for s, run in runs.items():
            r = ratio(run)
            ax.plot(epochs, [r[e - 1] for e in epochs], color=seed_col[s], lw=1.5, zorder=3)
        ax.set_title(title, loc="left")
        ax.set_xlabel("Epoch")
        ax.set_xlim(2, 20)
        ax.set_xticks([2, 5, 10, 15, 20])
        ax.set_ylim(0, 3.2)
    axes[0].set_ylabel("Predicted / annotated\nrebar pixels")
    axes[0].text(19.6, 0.9, "predicted = annotated", ha="right", va="top", fontsize=6.5, color=INK2)
    handles = [plt.Line2D([], [], color=seed_col[s], lw=1.5, label=f"Seed {s}") for s in SEEDS]
    fig.legend(handles=handles, loc="lower center", ncol=3, bbox_to_anchor=(0.5, -0.1))
    fig.tight_layout(w_pad=1.0)
    save(fig, "fig6_monitor")


# ------------------------------------------------------------------ Fig. 7: audit examples (real inspection images)
# One region per audit outcome, each with the same verdict from both reviewers (audit card ids; analysis/audit).
AUDIT_EXAMPLES = [("A300", "(a) Correct: bar inside\nspalling and rust"),
                  ("A414", "(b) Correct exception:\nthin cover"),
                  ("A456", "(c) Label missing:\nspalling"),
                  ("A392", "(d) Spalling annotated\nas erosion"),
                  ("A118", "(e) Label wrong:\nrust stain"),
                  ("A038", "(f) Label wrong:\nsteel plate")]
AUDIT_STYLE = {"Spalling": ("#1e78ff", "-", "Spalling"), "Cavity": ("#3cc83c", "-", "Cavity"),
               "Rockpocket": ("#dc3cdc", "-", "Rock pocket"), "Rust": ("#ff9600", (0, (1, 1.5)), "Rust"),
               "Hollowareas": ("#ffe600", (0, (5, 3)), "Hollow area"), "WConccor": ("#00d2d2", "-.", "Erosion"),
               "ExposedRebars": ("#ff2828", (0, (4, 2)), "Other exposed rebar")}


def audit_example_data():
    """Card id -> (sample, region index, title) for the figure, read from the audit files."""
    audit = ROOT / "analysis" / "audit"
    key2 = {r["card_id"]: r for r in read_csv(audit / "round2" / "audit2_key.csv")}
    wanted = {key2[c]["image"] for c, _ in AUDIT_EXAMPLES}
    samples = {}
    for s in json.loads((ROOT / "Voxel51_dacl10k" / "samples.json").read_text(encoding="utf-8"))["samples"]:
        name = s.get("name") or Path(s["filepath"]).stem
        if name in wanted:
            samples[name] = s
    return [(c, samples[key2[c]["image"]], int(key2[c]["region"]), title) for c, title in AUDIT_EXAMPLES]


REVIEW_FILL = (1, 0.16, 0.16, 0.12)   # light fill, so the bar, stain or object underneath stays visible


def fig_audit_examples(overlay=True, name="fig7_audit_examples"):
    """overlay=False draws the same crops without annotations (supplementary figure); a thin dashed frame marks the
    reviewed region, as on the review page."""
    import cv2
    import numpy as np
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch, Polygon, Rectangle
    fig, axes = plt.subplots(2, 3, figsize=(6.6, 5.44 if overlay else 4.94))   # square tiles, labels under them
    for ax, (card, sample, region, title) in zip(axes.ravel(), audit_example_data()):
        img = cv2.cvtColor(cv2.imread(str(ROOT / "Voxel51_dacl10k" / sample["filepath"])), cv2.COLOR_BGR2RGB)
        h, w = img.shape[:2]
        polylines = sample["semseg_ground_truth_filled"]["polylines"]
        target = [p for p in polylines if p["label"] == "ExposedRebars"][region]
        pts = np.array([pt for sh in target["points"] for pt in sh]) * [w, h]
        (x0, y0), (x1, y1) = pts.min(axis=0), pts.max(axis=0)
        side = min(max(3 * max(x1 - x0, y1 - y0), 0.18 * max(w, h)), w, h)   # square crop around the region
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        left, top = max(0, cx - side / 2), max(0, cy - side / 2)
        right, bottom = min(w, left + side), min(h, top + side)
        left, top = max(0, right - side), max(0, bottom - side)
        crop = img[int(top):int(bottom), int(left):int(right)]
        scale = min(1.0, 900 / max(crop.shape[:2]))             # embed the crop only, at most 900 px
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        ax.imshow(crop, extent=(int(left), int(right), int(bottom), int(top)), zorder=0)
        if not overlay:   # unannotated photograph: only a dashed frame around the reviewed region
            pad = 0.06 * side
            ax.add_patch(Rectangle((x0 - pad, y0 - pad), x1 - x0 + 2 * pad, y1 - y0 + 2 * pad, fill=False,
                                   edgecolor="white", linestyle=(0, (4, 3)), linewidth=1.1, zorder=2))
        for sh in (target["points"] if overlay else []):    # region under review: light fill under the other outlines
            if len(sh) >= 3:
                ax.add_patch(Polygon(np.array(sh) * [w, h], closed=True, facecolor=REVIEW_FILL,
                                     edgecolor="#ff2828", linewidth=1.3, zorder=2))
        for p in (polylines if overlay else []):
            if p is target or p["label"] not in AUDIT_STYLE:
                continue
            col, ls, _ = AUDIT_STYLE[p["label"]]
            for sh in p["points"]:
                if len(sh) >= 3:
                    ax.add_patch(Polygon(np.array(sh) * [w, h], closed=True, fill=False, edgecolor=col, linestyle=ls,
                                         linewidth=1.2, zorder=3))
        ax.set_xlim(int(left), int(right))
        ax.set_ylim(int(bottom), int(top))
        ax.set_xticks([])
        ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(True)
            s.set_color(AXIS)
        ax.grid(False)
        ax.set_xlabel(title, fontsize=7.5, loc="left", labelpad=3, linespacing=1.15, color=INK)   # label under the tile
    if overlay:
        handles = [Patch(facecolor=REVIEW_FILL, edgecolor="#ff2828", label="Region under review")] + \
                  [Line2D([], [], color=c, linestyle=ls, linewidth=1.4, label=lab) for c, ls, lab in AUDIT_STYLE.values()]
        fig.legend(handles=handles, loc="lower center", ncol=4, fontsize=6.8, bbox_to_anchor=(0.5, -0.005),
                   handlelength=2.2, columnspacing=1.2)
    fig.subplots_adjust(left=0.01, right=0.99, top=0.995, bottom=0.156 if overlay else 0.073, wspace=0.06, hspace=0.2)
    save(fig, name)


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    fig_overview()
    rr = rules_data()
    fig_relations(rr)
    table_rules(rr)
    table_mined()
    table_classes()
    fig_consistency()
    table_consistency()
    table_ruleloss()
    fig_ruleloss()
    fig_tradeoff()
    table_posthoc()
    warning_sign()
    fig_monitor()
    fig_audit_examples()
    fig_audit_examples(overlay=False, name="figS1_audit_examples_raw")
    print("\n".join(numbers))
    print("figures:", sorted(p.name for p in FIG.glob("*.pdf")))
    print("tables:", sorted(p.name for p in TAB.glob("*.tex")))
