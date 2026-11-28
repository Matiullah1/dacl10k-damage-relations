# Engineering-informed damage relations in concrete bridge inspection

Code, derived results and expert audit verdicts for the paper

> M. Ullah, V. Plevris, A. Ahmad, M. Noman. *Engineering-Informed Damage Relations in Concrete Bridge Inspection:
> Segmentation Consistency and Annotation Quality.* Submitted to *Advanced Engineering Informatics* (2026).
> The full citation will be added on publication.

The study tests whether spatial relations between damage classes that follow from reinforced-concrete deterioration
(for example, exposed reinforcement lying inside spalling, cavities or rock pockets, or near rust) are supported by
the dacl10k annotations, emerge in unconstrained segmentation models, help as a fuzzy-logic training loss, help to
review predictions, and reveal annotation errors in a two-reviewer expert audit.

## What this repository contains

| Folder | Contents |
|---|---|
| `analysis/` | Relation analysis against shuffled layouts (`relation_stats.ps1`, outputs `rules.csv`, `summary.txt`, `pairs_*.csv`), its independent second set of draws (`relations_seed7_check/`), the CODEBRIM comparison (`codebrim/`), the label-free monitor (`monitor/`), prediction and annotation screening (`screening/`), the near-duplicate list (`near_duplicates/`) and the annotation audit (`audit/`) |
| `analysis/audit/round2/` | Audit key, the verdicts and notes of both reviewers (`package/audit2_verdicts_reviewer1.csv`, `..._reviewer2.csv` by card; `verdicts_reviewerN.csv` by review id) and the audit and screening results: verdict shares, error types, reviewer agreement, photograph-level bootstrap intervals and estimated error recovery |
| `notebooks/` | Google Colab notebooks for training, evaluation, test-dev predictions and the screening model outputs |
| `runs/` | For every training run: `config.json`, `train_log.txt`, `train_images.txt` (the 694-image 10% subset for the reduced-data runs), `metrics.json` and the evaluation tables; `queue_log.txt` |
| `repeat_runs/` | Repeat of the seed-42 reduced-data baseline, epochs 1-20, used only for the training-monitor curve (Fig. 5) |
| `paper/scripts/` | `make_figures.py` (all figures and generated tables), `export_figure_data.py` (figure-data workbooks), `verify_claims.py` (checks every result number in the manuscript against the files here), `check_latex.py` |
| `paper/tables/`, `paper/figure_data/` | Generated tables and the data behind each figure |

**Not included:** the dacl10k images and annotations, the CODEBRIM annotations (their licences do not allow
redistribution here; see *Data* below), the model checkpoints (about 550 MB each), the audit review pages and the
script that built them (the pages contain dataset images; no result depends on them), the times at which each card
was reviewed, and the manuscript source, which will be added after publication. `verify_claims.py` therefore needs the manuscript file and the datasets to run.

## Data

* **dacl10k, version 2** (Flotzinger et al., WACV 2024; licence CC BY-NC 4.0 as stated by the dataset authors).
  The study used the copy distributed by Voxel51 on Hugging Face (`Voxel51/dacl10k`, FiftyOne format). Place its
  files (`samples.json` and `data/`) in a folder `Voxel51_dacl10k/` at the repository root, for example with
  `huggingface-cli download Voxel51/dacl10k --repo-type dataset --local-dir Voxel51_dacl10k`.
* **CODEBRIM** (Mundt et al., CVPR 2019; Zenodo, DOI 10.5281/zenodo.2620293; non-commercial use).
  `analysis/codebrim/fetch_codebrim_annotations.py` downloads only the XML annotation files into `external/codebrim/`.

## Requirements

* Analysis and figures: Python with the packages in `requirements.txt` (tested with Python 3.14 and the versions
  listed there); Windows PowerShell 5.1 or PowerShell 7 for `relation_stats.ps1` (it compiles embedded C#).
* Training and model outputs: Google Colab with a GPU; the notebooks install `segmentation-models-pytorch` themselves
  and expect the project folder on Google Drive at `MyDrive/dacl10k dataset`.

## Reproducing the results

All result files are included, so steps 4-8 can be re-run from them without a GPU; the run summary, the audit
results, the bootstrap intervals and the same-scene check, for example, are reproduced exactly from this repository
alone. Scripts that read images or the original annotations (`build_audit.py`, `resolution_check.py`,
`figure_candidates.py` and `make_figures.py` for the audit-example figure) also need dacl10k. Paths are relative to
the repository root.

1. **Relations in the annotations** (needs dacl10k):
   `powershell -File analysis/relation_stats.ps1 -NullDraws 30 -PairDraws 10 -Seed 42`
   and, for the independent second set of draws,
   `powershell -File analysis/relation_stats.ps1 -NullDraws 30 -PairDraws 10 -Seed 7 -OutDir analysis/relations_seed7_check`.
2. **CODEBRIM**: `python analysis/codebrim/fetch_codebrim_annotations.py --extract "\.xml$"`, then
   `python analysis/codebrim/codebrim_relations.py --ann external/codebrim/original_dataset/annotations`.
3. **Training and evaluation** (Colab): `notebooks/dacl10k_baseline_rule_check.ipynb` (baselines; full data and the
   seed-42 10% baseline), `notebooks/dacl10k_rule_loss.ipynb` (rule-loss runs with lambda 1 and 5, and the seed-43/44
   baselines with `USE_RULE_LOSS = False`), `notebooks/dacl10k_run_queue.ipynb` (runs a list of configurations in
   sequence), `notebooks/dacl10k_testdev_monitor.ipynb` (test-dev predictions) and
   `notebooks/dacl10k_seed42_ratio_repeat.ipynb` (the repeat run in `repeat_runs/`).
4. **Run summary**: `python analysis/summarize_runs.py --runs runs --out analysis/runs_summary.csv`.
5. **Prediction review**: `python analysis/monitor/label_free_monitor.py`.
6. **Annotation audit**: `python analysis/audit/build_audit.py --dataset Voxel51_dacl10k --out analysis/audit`
   (all exposed-reinforcement polygons, rule flags and the audit sample), `python analysis/audit/resolution_check.py`,
   then, from `analysis/audit`, `python round2_analysis.py` (verdict shares, error types, agreement) and
   `python clustered_intervals.py` (photograph-level bootstrap intervals).
7. **Annotation screening**: `notebooks/dacl10k_screening.ipynb` parts A-C (Colab) write the model scores in
   `analysis/screening/annotation_confidence.csv` and `annotation_host.csv`; then, for each reviewer N,
   `python analysis/screening/screening.py --verdicts round2/verdicts_reviewerN.csv --results analysis/audit/round2/screening_reviewerN.json`,
   followed by `python analysis/screening/host_comparator.py` and `python analysis/screening/same_scene_sensitivity.py`.
8. **Figures and tables**: `python paper/scripts/make_figures.py` and `python paper/scripts/export_figure_data.py`.

Bootstrap intervals use fixed seeds; Monte Carlo errors of the interval limits are about 0.1 percentage points.

## Licences

* Code (`*.py`, `*.ps1`, `*.ipynb`): MIT licence, see `LICENSE`.
* Derived data (all `*.csv`, `*.json`, `*.txt`, `*.tex` and `*.xlsx` files): CC BY-NC 4.0, see `LICENSE-DATA.md`.
  They are derived from dacl10k and, for the CODEBRIM tables, from CODEBRIM; please also cite those datasets.
