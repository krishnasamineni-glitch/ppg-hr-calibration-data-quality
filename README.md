# Calibration data composition and personalized wrist heart-rate estimation

Code, protocol documents, configuration files and subject-level result files for the article

**Effect of calibration data composition on accuracy and safety of personalized wrist heart-rate estimation from photoplethysmography**
V. Devalla and S. Peddakrishna, School of Electronics Engineering, VIT-AP University, India.

## Repository layout

| Folder | Content |
|---|---|
| `01_ppg_dalia_analysis/pipeline/` | Main pipeline on PPG-DaLiA: windowing, compact residual network, leave-one-subject-out training, operators OFFSET, SOA, AFP, SOA+AFP, HEAD and FULL, three-seed runs, block-placement robustness |
| `01_ppg_dalia_analysis/control_and_recency/` | Control calibration sets, recency against heart-rate resemblance, SOA shrinkage grid, AFP variants, ridge model and activity analyses, with the batch files that ran them |
| `02_wesad_beliefppg_evaluation/` | Evaluation on WESAD and with BeliefPPG: data preparation, the frozen protocol document with its SHA-256 manifest, run scripts and analysis script |
| `03_label_free_procedure/` | Label-free procedure P: frozen protocol document with its SHA-256 manifest, run and analysis scripts |
| `results/` | Subject-level result files and summary tables of the three analyses |
| `manuscript_figures/` | Scripts and plotting data that redraw every figure of the article |
| `analysis_scripts_tables/` | Scripts that build the LaTeX tables from the result files, run from inside this folder |

## Data

The datasets are not redistributed here.

- PPG-DaLiA: https://doi.org/10.24432/C53890
- WESAD: https://archive.ics.uci.edu/dataset/465/wesad+wearable+stress+and+affect+detection

Set the dataset paths as described in `01_ppg_dalia_analysis/pipeline/README.md` and `02_wesad_beliefppg_evaluation/README_RUN.md`.

## Running

1. `pip install -r requirements.txt` (Python 3.11; set `TF_USE_LEGACY_KERAS=1` for TensorFlow 2.17).
2. PPG-DaLiA analysis: follow `01_ppg_dalia_analysis/pipeline/README.md` (`run_all_stages.py`, `multiseed.py`), then the batch files in `control_and_recency/`.
3. WESAD and BeliefPPG evaluation: `02_wesad_beliefppg_evaluation/README_RUN.md`.
4. Label-free procedure: `03_label_free_procedure/README_RUN.md`.
5. Figures: `python manuscript_figures/f_schem.py`, then `f_data.py`, `f_conf.py` and `f_ga.py`. Output is written to `manuscript_figures/output/`. `fig02_network.tex` builds Figure 2 with `pdflatex`.

## Frozen protocols

The protocol documents of the evaluation on WESAD and with BeliefPPG (`PREREGISTRATION.md`, frozen 27 November 2026) and of the label-free procedure (`PREREGISTRATION_E.md`, frozen 1 December 2026) were frozen together with the code that implements them, and the SHA-256 hashes are in the manifest files. They were not registered with a public registry. Check the hashes with `freeze_check.py` and `freeze_check_E.py`. `DEVIATIONS.md` and `DEVIATIONS_E.md` list any change made after freezing.

## Statistics

Two-sided paired Wilcoxon signed-rank tests on 15 subject-level errors, Benjamini-Hochberg correction within the families defined in the article, subject-cluster bootstrap intervals. Every test is applied within one seed.

## Third-party code

BeliefPPG (MIT licence) is included unchanged in `third_party/beliefppg/` of the two evaluation folders, with its licence file.

## Licence

MIT, see `LICENSE`.
