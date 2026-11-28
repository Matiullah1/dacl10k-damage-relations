"""Exports the data plotted in each figure of the paper to its own Excel workbook (paper/figure_data/).

The values come from the same functions and result files as make_figures.py, so they match the figures exactly.
Derived values (means, standard deviations, differences, ratios) are Excel formulas over the per-run values.
Each workbook has a "Data" sheet and an "About" sheet with the figure caption, the source files and notes.
Figure 1 is a diagram; its workbook lists the box texts.

Usage:  python -I export_figure_data.py   (then open and save each workbook in Excel or LibreOffice so the formulas are recalculated)
"""
import csv
import re
import sys
from pathlib import Path

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font
from openpyxl.utils import get_column_letter

sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_figures as mf  # noqa: E402  (reads the result files on import, draws nothing)

OUT = mf.PAPER / "figure_data"
FONT, BOLD, TITLE = Font(name="Arial", size=10), Font(name="Arial", size=10, bold=True), Font(name="Arial", size=12, bold=True)
U, D = "post unfiltered: ", "post drop rule-breaking regions: "


def new_book():
    wb = Workbook()
    ws = wb.active
    ws.title = "Data"
    return wb, ws


def write_table(ws, header, rows, widths, formats):
    """Header in row 1 and rows below; formats[i] is the number format of column i (None for text)."""
    ws.append(header)
    for row in rows:
        ws.append(row)
    for cell in ws[1]:
        cell.font = BOLD
        cell.alignment = Alignment(wrap_text=True, vertical="top")
    for r in ws.iter_rows(min_row=2):
        for cell, fmt in zip(r, formats):
            cell.font = FONT
            if fmt:
                cell.number_format = fmt
    for i, w in enumerate(widths, start=1):
        ws.column_dimensions[get_column_letter(i)].width = w
    ws.freeze_panes = "A2"


def write_about(wb, title, caption, sources, notes):
    ws = wb.create_sheet("About")
    ws["A1"] = title
    ws["A1"].font = TITLE
    lines = [("Caption in the paper", caption), ("Source files", sources)] + [("Note", n) for n in notes]
    for i, (k, v) in enumerate(lines, start=3):
        ws.cell(i, 1, k).font = BOLD
        c = ws.cell(i, 2, v)
        c.font = FONT
        c.alignment = Alignment(wrap_text=True, vertical="top")
    ws.column_dimensions["A"].width = 22
    ws.column_dimensions["B"].width = 110


def fig1():
    rows = []
    for title, lines, arrow in mf.OVERVIEW_INPUTS:
        rows += [["Input", title, "bullet", t] for t in lines] + [["Input", title, "arrow to step 1", arrow]]
    for k, (title, columns, finding) in mf.OVERVIEW_STEPS.items():
        rows += [[f"Step {k}", title, "bullet", t] for col in columns for t in col]
        if finding:
            rows.append([f"Step {k}", title, "result (shaded)", finding])
        if k == 1:
            rows += [["Rule set", mf.OVERVIEW_RULES[0], "rule", t] for t in mf.OVERVIEW_RULES[1:]]
        if k == 2:
            rows.append(["Arrow", "Step 2 to steps 3-5", "label", mf.OVERVIEW_USES])
    rows.append(["Synthesis", "", "text", mf.OVERVIEW_CONCLUSION])
    wb, ws = new_book()
    write_table(ws, ["Element", "Box title", "Part", "Text"], rows, [12, 30, 16, 95], [None] * 4)
    write_about(wb, "Figure 1: study framework",
                "Study framework: five connected stages.",
                "paper/scripts/make_figures.py, OVERVIEW_* texts and fig_overview (diagram; no measured data)",
                ["The figure is a flow chart: three input boxes feed step 1, whose rule set feeds step 2; steps 3-5 "
                 "use the rule set with the baselines of step 2 and lead to the synthesis box. This sheet lists the "
                 "text of every box in reading order, one row per line item."])
    wb.save(OUT / "Fig1_overview.xlsx")


def fig2():
    rows = sorted(mf.rules_data(), key=lambda r: r["lift"])
    wb, ws = new_book()
    data = [[r["name"], r["kind"], r["n"], r["copresent"], r["hold"], r["obs"], r["null"], r["lift"],
             f'=IF(AND(E{i}>=70,H{i}>=1.5),"yes","no")'] for i, r in enumerate(rows, start=2)]
    write_table(ws, ["Rule (A relation B)", "Type", "Class-A regions", "B present in image (%)", "Holds, all A regions (%)",
                     "Observed, B present (%)", "Shuffled-layout null (%)", "Spatial lift (label in figure)",
                     "Strong rule (holds >= 70% and lift >= 1.5)"],
                data, [46, 8, 11, 13, 13, 13, 13, 13, 16], [None, None, "#,##0"] + ["0.0"] * 4 + ["0.00", None])
    write_about(wb, "Figure 2: candidate rules in the training annotations",
                "Observed and null relation frequencies when class B is present, ordered by spatial lift (labels).",
                "analysis/rules.csv, read by paper/scripts/make_figures.py (rules_data); same values as Table 3 (tab:rules)",
                ["Plotted bars: column F (observed, blue) and column G (null, grey). The number next to each pair is the "
                 "spatial lift in column H.",
                 "Rows are in the plotting order: ascending lift, i.e. from the bottom of the figure to the top.",
                 "The lift was computed from unrounded shares; rules.csv stores the shares to three decimals, so "
                 "observed / null from columns F and G can differ from column H in the second decimal.",
                 "Column I applies the pre-defined strong-rule criterion (formula)."])
    wb.save(OUT / "Fig2_relations.xlsx")


def fig3():
    low = [mf.val(mf.BASE10[s], "ER outside host %") for s in mf.SEEDS]
    wb, ws = new_book()
    data = [["Annotations (labels)", None, None, None, mf.LABELS_OUTSIDE, "=E2", None],
            ["MiT-B3, 10% of training data (3 seeds)", *low, None, "=AVERAGE(B3:D3)", "=STDEV(B3:D3)"],
            ["MiT-B3, all training data", None, None, None, mf.val(mf.FULL["MiT-B3"], "ER outside host %"), "=E4", None],
            ["ResNeXt-50, all training data", None, None, None, mf.val(mf.FULL["ResNeXt-50"], "ER outside host %"), "=E5", None]]
    write_table(ws, ["Bar (top to bottom)", "Seed 42 (%)", "Seed 43 (%)", "Seed 44 (%)", "Single value (%)",
                     "Plotted bar (%)", "Error bar: SD over seeds (%)"], data, [38, 12, 12, 12, 13, 13, 16],
                [None] + ["0.00"] * 6)
    write_about(wb, "Figure 3: rule consistency of the annotations and the baselines",
                "Host-rule violation rates in validation annotations and baseline predictions. Dots: individual reduced-data runs; bar: standard deviation.",
                "Annotations: runs/fpn_mit_b3_512/metrics.json (rule_checks, labels_violated_pct). Models: "
                "analysis/runs_summary.csv, column 'ER outside host %'. Same values as Table 6 (tab:consistency)",
                ["Values are percentages of exposed-reinforcement regions on the validation split. A region counts as "
                 "outside its host when less than half of it lies inside spalling, cavity or rock pocket.",
                 "For the low-data model the bar is the mean of the three seeds (column F), the error bar is the sample "
                 "standard deviation (column G) and the dots are columns B-D. The figure prints the value rounded to one "
                 "decimal.",
                 "Runs: MiT-B3 10% = fpn_mit_b3_512_frac10 (seed 42), fpn_mit_b3_512_frac10_baseline_seed43, "
                 "fpn_mit_b3_512_frac10_baseline_seed44; MiT-B3 all = fpn_mit_b3_512; ResNeXt-50 all = fpn_resnext50_32x4d_512."])
    wb.save(OUT / "Fig3_consistency.xlsx")


def fig4():
    panels = [("ER outside host %", "(a) Rule-violating predictions: outside host (%)"),
              ("IoU ExposedRebars", "(b) Exposed-rebar IoU (%)"),
              ("ER px covered % (rule-following labels)", "(c) Recall of rule-following labels: pixel recall (%)")]
    groups = [(0, lambda s: mf.BASE10[s]), (1, lambda s: mf.RULE(1, s)), (5, lambda s: mf.RULE(5, s))]
    wb, ws = new_book()
    data, r = [], 2
    for key, label in panels:
        for lam, run in groups:
            data.append([label, lam, *[mf.val(run(s), key) for s in mf.SEEDS], f"=AVERAGE(C{r}:E{r})", f"=STDEV(C{r}:E{r})",
                         *[run(s) for s in mf.SEEDS]])
            r += 1
    write_table(ws, ["Panel and y-axis", "Rule-loss weight λ (0 = baseline)", "Seed 42", "Seed 43", "Seed 44",
                     "Mean (large dot)", "SD (error bar)", "Run, seed 42", "Run, seed 43", "Run, seed 44"],
                data, [48, 13, 10, 10, 10, 12, 12, 40, 44, 44], [None, "0"] + ["0.00"] * 5 + [None] * 3)
    write_about(wb, "Figure 4: effect of the rule-loss weight (10% of the training data)",
                "Effect of the rule-loss weight under reduced-data training. Large markers and bars: mean ± standard deviation over three seeds; small markers: individual runs.",
                "analysis/runs_summary.csv, columns 'ER outside host %', 'IoU ExposedRebars' and "
                "'ER px covered % (rule-following labels)'. Same values as Table 7 (tab:ruleloss)",
                ["All values are % on the validation split. The line in each panel joins the three means.",
                 "Columns H-J name the training runs (folders under runs/)."])
    wb.save(OUT / "Fig4_rule_loss.xlsx")


def fig5():
    names = {mf.BASE10[42]: "MiT-B3, 10%, seed 42", mf.BASE10[43]: "MiT-B3, 10%, seed 43",
             mf.BASE10[44]: "MiT-B3, 10%, seed 44", mf.FULL["MiT-B3"]: "MiT-B3, 100%", mf.FULL["ResNeXt-50"]: "ResNeXt-50, 100%"}
    wb, ws = new_book()
    data, r = [], 2
    for run in list(mf.BASE10.values()) + list(mf.FULL.values()):
        data.append(["Rules after prediction (delete)", names[run], run, run, mf.val(run, U + "ER recall %"),
                     mf.val(run, D + "ER recall %"), int(mf.val(run, U + "false-positive blobs")),
                     int(mf.val(run, D + "false-positive blobs")), f"=F{r}-E{r}", f"=100*(H{r}/G{r}-1)"])
        r += 1
    for lam in (1, 5):
        for s in mf.SEEDS:
            b, rr = mf.BASE10[s], mf.RULE(lam, s)
            data.append([f"Rule loss λ = {lam}", f"seed {s}", b, rr, mf.val(b, U + "ER recall %"), mf.val(rr, U + "ER recall %"),
                         int(mf.val(b, U + "false-positive blobs")), int(mf.val(rr, U + "false-positive blobs")),
                         f"=F{r}-E{r}", f"=100*(H{r}/G{r}-1)"])
            r += 1
    write_table(ws, ["Series (marker)", "Point", "Run before", "Run after", "Pixel recall before (%)", "Pixel recall after (%)",
                     "False-positive regions before", "False-positive regions after",
                     "x: change in pixel recall (percentage points)", "y: change in false-positive regions (%)"],
                data, [30, 20, 40, 44, 12, 12, 13, 13, 16, 16], [None] * 4 + ["0.00", "0.00", "0", "0", "0.00", "0.0"])
    write_about(wb, "Figure 6: false alarms against recall",
                "Changes in false-positive regions and pixel recall after rule-based filtering or training, relative to the matched baseline.",
                "analysis/runs_summary.csv, columns 'post unfiltered: ER recall %', 'post unfiltered: false-positive "
                "blobs', 'post drop rule-breaking regions: ER recall %' and 'post drop rule-breaking regions: "
                "false-positive blobs' (make_figures.py, posthoc_points). Rules after prediction: same values as Table 8 "
                "(tab:posthoc)",
                ["Rules after prediction: 'before' is the unfiltered prediction and 'after' the same prediction with "
                 "rule-breaking regions deleted (same run in columns C and D).",
                 "Rule loss: 'before' is the unfiltered prediction of the same-seed baseline and 'after' the unfiltered "
                 "prediction of the rule-loss model.",
                 "Plotted coordinates: column I (x) and column J (y). Pixel recall and false-positive regions refer to "
                 "exposed reinforcement on the validation split; a false-positive region overlaps no annotated exposed "
                 "reinforcement."])
    wb.save(OUT / "Fig6_tradeoff.xlsx")


def fig6():
    def ratio(run):
        return [float(m.group(1)) if (m := re.search(r"pred/label ([0-9.]+)", line)) else None
                for line in ((run if isinstance(run, Path) else mf.RUNS / run) / "train_log.txt").read_text().splitlines()]
    series = [("Baseline, seed 42 (repeat run)", mf.REPEAT42), ("Baseline, seed 43", mf.BASE10[43]),
              ("Baseline, seed 44", mf.BASE10[44])] + \
             [(f"Rule loss λ = {lam}, seed {s}", mf.RULE(lam, s)) for lam in (1, 5) for s in mf.SEEDS]
    ratios = {name: ratio(run) for name, run in series}
    wb, ws = new_book()
    write_table(ws, ["Epoch"] + [name for name, _ in series],
                [[e] + [ratios[name][e - 1] for name, _ in series] for e in range(2, 21)],
                [8] + [15] * len(series), ["0"] + ["0.000"] * len(series))
    write_about(wb, "Figure 5: early suppression of exposed reinforcement by the rule loss",
                "Predicted-to-annotated reinforcement pixel ratio on training batches, epochs 2-20, for each training "
                "condition; line colour marks the seed. The seed-42 baseline line comes from a repeat run with identical "
                "settings.",
                "runs/<run>/train_log.txt, value after 'pred/label' on the line of each epoch (make_figures.py, fig_monitor)",
                ["A ratio of 1 (grey horizontal line in the figure) means the model predicts as many exposed-reinforcement "
                 "pixels as are annotated. Epoch 1 is omitted, as in the figure.",
                 "Panels: (a) baseline, seeds 42-44, columns B-D; (b) rule loss with lambda = 1, "
                 "columns E-G; (c) rule loss with lambda = 5, columns H-J. All lines solid; colour = seed, the same in every "
                 "panel: blue = seed 42, orange = seed 43, green = seed 44."] +
                [f"{name}: run {run.relative_to(mf.ROOT).as_posix() if isinstance(run, Path) else run}"
                 for name, run in series])
    wb.save(OUT / "Fig5_training_monitor.xlsx")


def fig7():
    audit = mf.ROOT / "analysis" / "audit"
    key1 = {r["review_id"]: r for r in mf.read_csv(audit / "audit_key.csv")}
    key2 = {r["card_id"]: r for r in mf.read_csv(audit / "round2" / "audit2_key.csv")}
    read = lambda p: list(csv.DictReader(open(p, newline="", encoding="utf-8-sig")))   # the exports carry a byte-order mark
    ver = {n: {r["card_id"]: r for r in read(audit / "round2" / "package" / f"audit2_verdicts_reviewer{n}.csv")} for n in (1, 2)}
    rows = []
    for card, title in mf.AUDIT_EXAMPLES:
        k = key1[key2[card]["review_id"]]
        rows.append([title.replace("\n", " "), card, key2[card]["image"], int(key2[card]["region"]), k["group"],
                     float(k["inside_host"]), float(k["inside_rust"]), ver[1][card]["verdict"], ver[1][card]["note"],
                     ver[2][card]["verdict"], ver[2][card]["note"]])
    wb, ws = new_book()
    write_table(ws, ["Panel", "Audit card", "dacl10k image", "Exposed-rebar polygon (index)", "Group", "Share inside host",
                     "Share inside rust", "Reviewer 1 verdict", "Reviewer 1 note", "Reviewer 2 verdict", "Reviewer 2 note"],
                rows, [34, 10, 24, 12, 10, 10, 10, 12, 26, 12, 26],
                [None, None, None, "0", None, "0.00", "0.00", None, None, None, None])
    write_about(wb, "Figure 7: examples of audit outcomes",
                "Audit examples with the same verdict from both reviewers: (a) rule-following control; (b) correct label, "
                "thin cover; (c) missing spalling; (d) spalling labelled only as erosion; (e) rust stain and (f) steel "
                "plate labelled as exposed reinforcement. Red outline and light fill: region under review. Crops of "
                "dacl10k photographs, CC BY-NC 4.0.",
                "analysis/audit/round2/audit2_key.csv, analysis/audit/audit_key.csv, "
                "analysis/audit/round2/package/audit2_verdicts_reviewer1.csv and ..._reviewer2.csv; images and polygons "
                "from Voxel51_dacl10k/samples.json (make_figures.py, fig_audit_examples)",
                ["Shares inside host and rust are measured on the polygon rasterised at 1,024 px (long side).",
                 "The photographs are not included here; they are files of the public dacl10k dataset (CC BY-NC 4.0)."])
    wb.save(OUT / "Fig7_audit_examples.xlsx")


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    OUT.mkdir(exist_ok=True)
    for f in (fig1, fig2, fig3, fig4, fig5, fig6, fig7):
        f()
    print("wrote", sorted(p.name for p in OUT.glob("*.xlsx")))


if __name__ == "__main__":
    main()
