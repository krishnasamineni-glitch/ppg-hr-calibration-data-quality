# Pre-registration: confirmation study C

**Paper:** *Calibration data for few-shot personalization of wrist photoplethysmography heart-rate networks: resemblance to later use outweighs temporal spread.* Authors: V. Devalla and S. Peddakrishna, VIT-AP University.

**Frozen on:** 27 November 2026. No data of WESAD and no BeliefPPG model had been analysed by the authors before this date. The SHA-256 hashes of this file and of the analysis code are listed in `FREEZE_MANIFEST.txt`. Each run checks them and logs them, and every later change goes into `DEVIATIONS.md`.

## 1. Purpose

The decomposition in the paper was exploratory. It used one dataset (PPG-DaLiA), one compact network, and arms defined after the main comparison. This study tests its central claim prospectively on a second dataset and with a strong open model.

The central claim: **the error of a personalized model increases with the difference between the heart rate of the calibration windows and the heart rate of later use, beyond the effect of the distance in time.**

## 2. Data

- **D1, WESAD** (Schmidt et al., ICMI 2018): 15 subjects (S2–S11, S13–S17), wrist BVP at 64 Hz and wrist acceleration at 32 Hz from the Empatica E4.
  - The reference heart rate is derived from the chest ECG at 700 Hz. R-peaks are detected with NeuroKit2 (`ecg_clean` and `ecg_peaks`, method "neurokit"). RR intervals outside 0.3–2.0 s are removed.
  - The label of each 8 s window, starting every 2 s, is 60 / mean RR over the intervals whose closing beat falls inside the window. A window needs at least 4 intervals; otherwise it is invalid.
  - Protocol labels 0–4 serve as activity labels.
- **D2, PPG-DaLiA**: 15 subjects, used here only with the strong model.

Partition, identical to the paper:
- The first half of each recording is the calibration region.
- The test region starts after an 8 s guard; all compared conditions share the same test windows.
- Windows with an invalid reference are never used for calibration or scoring.

## 3. Models and operators

- **M1, the residual network of the paper.**
  - Identical architecture and training: leave-one-subject-out with validation subject k+1, Adam 1e-3, batch 64, at most 60 epochs, early stopping patience 8, learning rate halved after 4.
  - Trained on D1 with seeds 42, 1 and 123.
  - Operators: BASE; OFFSET; **AFP (primary)**: batch-normalization scale and shift plus output bias, Adam 1e-3, 50 epochs, batch 32, BN in inference mode, dropout off, last epoch kept; FULL (Adam 1e-4, 50 epochs).
- **M2, BeliefPPG** (Bieri et al., UAI 2023, MIT licence, commit 751cf56).
  - Official architecture with time backbone, spectral and time-domain inputs, binned output with 64 bins over 30–210 bpm, Gaussian transition prior fitted on the training subjects, online belief propagation for decoding (primary prediction).
  - Retrained from scratch with the same leave-one-subject-out folds, so no test subject is seen in training.
  - Runs: D2 with seed 42 (primary for M2); D1 with seed 42 (secondary).
  - Operators: BASE; OFFSET (added to the decoded estimate); **BIAS (primary)**: bias-only fine-tuning of all bias vectors, the parameter-efficient analogue of AFP, since BeliefPPG has batch normalization only in its time backbone. Adam 1e-3, 50 epochs, batch 32. FULL (Adam 2.5e-5, 50 epochs). Batch-normalization layers are frozen during fine-tuning.

## 4. Calibration arms, all 300 s

| Arm | Definition | Uses test labels |
|---|---|---|
| contiguous_early | first 300 s | no |
| distributed | ten 30 s blocks, equally spaced over the calibration region | no |
| contiguous_late | 300 s block ending where the calibration region ends | no |
| early_hrmatched | 300 s block in the first half of the region, 10 s scan, mean HR closest to the test-region mean | **yes (oracle probe)** |
| early_active | earliest 300 s block with mean HR at or above the calibration-region median | no |
| hr_coverage | ten non-overlapping 30 s blocks on a 30 s grid whose mean HRs are closest to the 5th, 15th, …, 95th percentiles of the calibration-region HR | no (deployable rule) |

For every arm we record the window count, mean HR, HR gap (calibration mean HR minus test-region mean HR) and time gap (minutes from the mean calibration window centre to the start of the test region).

## 5. Outcome and analysis

**Outcome:** the subject-level mean absolute error on the test region.

**H1 (primary).** In the linear model MAE ~ |HR gap| + time gap, fitted over the 90 subject × arm cells of the primary operator, the coefficient of |HR gap| is positive. The 95 % percentile interval from a subject-cluster bootstrap (2000 resamples, seed 0) must have a lower bound above 0.
- For M1 on D1, the decisive fit uses the seed-mean cells; the per-seed fits are reported.
- For M2, the decisive fit is seed 42.

The contrasts below use two-sided paired Wilcoxon tests with Benjamini-Hochberg correction. The contrast family has six members: H2, H3, H5, S1, S2, S3. The family against BASE has the six arms. A hypothesis is supported when the adjusted p is below 0.05 and the effect has the stated direction.

- **H2:** early_hrmatched has a lower MAE than contiguous_early.
- **H3:** hr_coverage, a rule that uses no test labels, has a lower MAE than contiguous_early.
- **H4:** hr_coverage has a lower MAE than BASE.
- **H5:** contiguous_late has a lower MAE than contiguous_early.
- **Secondary (S1–S3):** distributed vs contiguous_early; early_active vs contiguous_early; early_hrmatched vs contiguous_late (recency). We also report the other operators, the error without the prior for M2, the bias, and the Spearman correlations, all descriptively.

**Reporting.** All results are reported whatever their direction, including failures of H1–H5. The decision text produced by `analyze.py` will be quoted unchanged.

**Interpretation rules:**
- If H1 holds in M1/D1 and in M2/D2, the paper's main claim generalizes to a second dataset and to a strong model.
- If H1 fails in either, the paper states that the claim is specific to that setting.
- H3 and H4 decide whether the paper can recommend a deployable selection rule.

## 6. Pre-registered deviations from the official BeliefPPG training (CPU feasibility and stability)

- **Loss normalization.** The Gaussian target of the binned regression loss is normalized per window, as described in the BeliefPPG paper. The released code normalizes over the whole batch. With TensorFlow 2.14, the fused softmax cross-entropy then receives targets that do not sum to one per window, and training diverged in our environment; a synthetic test showed the loss rising from 4.3 to above 9000 within 60 steps. The returned loss is the batch mean.
- **Training budget.** Early-stopping patience is 10 instead of 50, with at most 100 epochs and no train-time augmentation.
- **Session statistics.** The spectral and time-domain inputs are standardized per session, as in the official code. This uses the unlabeled signal of the whole session.
- **Fold scheme.** The leave-one-subject-out folds are those of the paper, not the 4-fold rotation of the official script.

## 7. Known limitations fixed in advance

- WESAD and PPG-DaLiA each contain one session per subject, so this study cannot test enrollment followed by use on later days.
- WESAD participants are mostly seated, so its heart-rate range is narrower than that of PPG-DaLiA.
- The oracle arm early_hrmatched is a mechanism probe, not a protocol.
