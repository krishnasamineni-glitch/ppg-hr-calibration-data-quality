# Reviewer-requested reruns (put these files next to config.py in PPG_HPC)

Copy this folder's files into `PPG_HPC\` (same level as `config.py`, `hpc_run.py`). Nothing existing is changed.
`<WORK_ROOT>` is the folder that holds `seed42`, `seed1`, `seed123` (from `hpc_paths.py`).
Each script is resumable and writes into `<results>\revision\...`.

## A. Cheap runs on the SAVED base models (no base-model retraining)

| Order | Script | Answers | Time | Output |
|---|---|---|---|---|
| 1 | `calibration_hr_stats.py --results <WORK_ROOT>\seed42` | R1 c2, R2 s2, R3 c2 (histograms, calibration-set HR and activity) | seconds | `revision\hrstats\*` |
| 2 | `control_calibration.py --results <WORK_ROOT>\seed42` (then seed1 with `--config-seed 1000`, seed123 with `--config-seed 123000`) | R1 c2, R2 s2, R3 c1 and c2 (separates activity diversity, proximity, spread, sample size) | about 30 min per seed | `revision\control\control_summary.csv/txt` |
| 3 | `afp_diagnostics.py --results <WORK_ROOT>\seed42` | R3 c6 (epoch curves, L2 and clipped AFP, calibration-only epoch selection) | 3 to 6 h | `revision\afp\afp_summary.txt` |
| 4 | `soa_sensitivity.py --results <WORK_ROOT>\seed42` | R3 s4.3 (SOA shrinkage constants) | 20 min | `revision\soa\soa_summary.txt` |
| 5 | `activity_subject_mae.py --results <WORK_ROOT>\seed42` | R3 s4.4 (per-subject activity MAE with intervals) | seconds | `revision\activity\*` |
| 6 | `linear_baseline.py --results <WORK_ROOT>\seed42` | R1 c1 (linear or spectral baseline) | 1 min | `revision\linear\linear_summary.txt` |
| 7 | `tflite_diff_v2.py --subject Sx --results <WORK_ROOT>\seedN` for x = 1..15 and the three seeds | R2 s3, R3 c7 (quantised tensors changed, several subjects and seeds) | 5 min per call | existing outputs of that script |

Quick test of any script: add `--subjects S5` (scripts 2 to 4).

## B. Runs that retrain the 15 base models (one seed is enough for a sensitivity analysis)

```
python variant_pipeline.py --tag causal  --causal      --work <WORK_ROOT>\variants     (R2 s4, R3 c5A)
python variant_pipeline.py --tag wide    --wide        --work <WORK_ROOT>\variants     (R1 c1, R2 s3, R3 s4.1)
python variant_pipeline.py --tag valprev --val-offset -1 --work <WORK_ROOT>\variants   (R3 s4.2)
```
Each run needs about the same time as one seed of the main study (5.5 to 30 h). Each writes
`<WORK_ROOT>\variants\<tag>\variant_summary.txt`.
`--wide` is a higher-capacity residual CNN, not a published architecture. If you want KID-PPG, EnhancePPG or BeliefPPG,
implement it in `ppgp\model.py` with the layer names `bn_*`, `head_dense1`, `head_out`, and run it with the same command.
A second dataset needs a new loader (`ppgp\data.py`) and is not scripted.

## What to send back
Zip every `revision` folder (all seeds) and every `variants\<tag>\variant_summary.txt` and `variants\<tag>\folds\*\predictions.csv`.
The manuscript, the highlighted version and the response sheet will then be updated, and the status changed from "not run".

## Not covered
Embedded-hardware latency, memory and saturation (R1 c4, R2 s3, R3 c7) need a microcontroller or wearable board.
