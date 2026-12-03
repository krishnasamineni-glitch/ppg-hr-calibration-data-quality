# Pre-registration: Study E, label-shift-aware personalization

**Paper:** few-shot personalization of wrist photoplethysmography heart-rate networks (V. Devalla and S. Peddakrishna, VIT-AP University).

**Frozen on:** 1 December 2026, before any Study E code was run on real data. The SHA-256 hashes of this file and of all code are in `FREEZE_MANIFEST_E.txt`. Every run logs them; any later change goes into `DEVIATIONS_E.md`.

## 1. What the authors knew before this freeze (disclosure)

- PPG-DaLiA was used to develop the heart-rate-resemblance hypothesis (main study and experiment R).
- Study C (frozen 27 Nov 2026) is complete. Its results are known to the authors:
  - H1 was confirmed for the residual network on WESAD and for BeliefPPG on WESAD, but not for BeliefPPG on PPG-DaLiA.
  - The deployable hr_coverage rule was not robustly supported.
  - BeliefPPG did not improve over its baseline with personalization.
- Study E was designed **in response to** these results. It tests a new procedure that had never been run on any data before this freeze. The fold models of Study C are reused unchanged.

## 2. Question

Can the unlabelled wrist data recorded after enrollment be used, without any reference heart rate, to:
1. estimate the calibration–use heart-rate gap;
2. choose calibration windows that match later use;
3. decide when not to personalize?

The framing: few-shot personalization of a heart-rate regressor is a **label-shift** problem. The heart-rate distribution of the calibration windows differs from that of later use.

## 3. Data, models and partition

- **Data:** WESAD (15 subjects) and PPG-DaLiA (15 subjects), the caches of Study C. Reference HR, windows and the calibration region are identical to Study C.
- **Models:** the same fold models as Study C, unchanged.
  - Residual network (AFP operator): WESAD seeds 42, 1, 123. PPG-DaLiA seeds 42, 1, 123, trained with the frozen Study C code because no Study C fold model exists for this setting.
  - BeliefPPG (BIAS operator): PPG-DaLiA and WESAD, seed 42.
  - All operator settings are those of Study C.
- **Partition per recording:**
  - The calibration region is the first half, labelled, as in Study C.
  - The **usage proxy U** is the first 10 minutes after the 8 s guard. Only the PPG and accelerometer are used there; its labels are never read.
  - The **scoring region Z** is every valid window starting at least 10 min + 8 s after the guard. All arms are scored on the same Z.

## 4. Arms (all of 300 s or ten 30 s blocks)

| Arm | Definition | Labels used |
|---|---|---|
| BASE | no personalization | none |
| early | first 300 s (the usual enrollment) | selected windows |
| late | last 300 s of the calibration region | selected windows |
| oracle_matched | ten 30 s grid blocks whose mean reference HR is closest to the 5th…95th percentiles of the reference HR in Z | **Z labels (oracle)** |
| **pred_matched** | ten 30 s grid blocks whose mean **base-model predicted HR** is closest to the 5th…95th percentiles of the predicted HR in U | selected windows only |
| early_rw | early, with label-shift weights w = q_U(p)/q_cal(p) on the predicted HR p (Gaussian kernels, bandwidth 3 bpm, clipped at 10× the mean, mean 1); BASE if the effective sample size is below 30 | selected windows only |
| early_gapgate | early if the estimated gap is at most 5 bpm in absolute value, otherwise BASE | selected windows only |
| **P_pm_gapgate (procedure P)** | pred_matched if its estimated gap is at most 5 bpm in absolute value, otherwise BASE | selected windows only |
| early_valgate, pm_valgate | fit on the first 80 % of the selection in time (overlapping windows purged); keep the personalization only if it lowers the MAE on the last 20 % against BASE, otherwise BASE | selected windows only |

**Estimated gap** (label-free) = mean predicted HR on the selected windows minus mean predicted HR on U. The model bias cancels in the difference.

**True gap** = mean reference HR on the selected windows minus mean reference HR on Z.

## 5. Hypotheses and decision rules

The unit is the subject. For the residual network the decisive value is the mean over the three seeds; per-seed results are reported. For BeliefPPG the single seed 42 is decisive.

- **E-H1 (estimator):** over the subject × {early, late, pred_matched, oracle_matched} cells, the Pearson correlation between the estimated and the true gap has a 95 % subject-cluster bootstrap lower bound above **0.5** (2000 resamples, seed 0).
- **E-H2 (selection):** P has a lower MAE than early. Two-sided paired Wilcoxon, Benjamini–Hochberg over the family {E-H2, S1 pred_matched vs early, S2 early_rw vs early, S3 P vs late, S4 oracle_matched vs early}; supported if adjusted p < 0.05 in the stated direction.
- **E-H3 (do no harm, procedure):** P is non-inferior to BASE. The upper 95 % bootstrap limit of mean(MAE_P − MAE_BASE) is below **0.5 bpm**.
- **E-H4 (do no harm, usual enrollment):** early_gapgate is non-inferior to BASE (same rule).
- **Secondary, descriptive:**
  - pm_valgate, early_valgate, pred_matched and early against BASE, with the same non-inferiority rule;
  - the recovery of the early-to-oracle gain by P;
  - gate rates;
  - per-seed results.

**Expectations stated in advance.** In WESAD the early block already resembles later use (Study C), so E-H2 is not expected there. WESAD mainly tests E-H1, E-H3 and E-H4.

**Interpretation rules:**
- **Gap estimator:** if E-H1 holds in a setting, the label-free gap estimate is called valid for that setting.
- **Selection:** if E-H2 and E-H3 both hold for both PPG-DaLiA settings, the paper claims that the label-free procedure improves calibration selection without harming accuracy.
- **Do no harm:** if E-H3 holds in all four settings, the paper claims the procedure does no harm. Otherwise it names the settings where it failed.
- **Reporting:** every outcome is reported whatever its direction. The decision text of `analyze_E.py` is quoted unchanged.

## 6. Blinding

`run_E.py` writes no error value to its log, only progress. The authors will not open the result CSV files before `analyze_E.py` has run on the complete set (RUN_E.bat step 9).

## 7. Deviations

None at freezing. Any later change goes into `DEVIATIONS_E.md` with its date and reason.
