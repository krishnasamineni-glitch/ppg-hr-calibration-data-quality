# Confirmation study C: how to run it on the HPC

This study tests the paper's main claim prospectively: a calibration heart rate that differs from later use raises the error.
- **Second dataset:** WESAD.
- **Strong open model:** BeliefPPG, retrained with leave-one-subject-out.
- **Protocol:** fixed in `PREREGISTRATION.md`. The hashes in `FREEZE_MANIFEST.txt` prove the protocol was not changed after the run started.

## Steps

1. **Download WESAD**, about 2.5 GB, from https://uni-siegen.sciebo.de/s/HGdUkoNlW1Ub0Gx/download. Unzip it so that `C:\PPG\data\WESAD\S2\S2.pkl` … `C:\PPG\data\WESAD\S17\S17.pkl` exist. If you use another folder, change `WESAD=` at the top of `RUN_CONFIRM.bat`.
2. **Copy this folder** to `C:\PPG\CONFIRM_C`. Keep it separate from PPG_HPC; nothing there is changed.
3. **Create the environment once.** It is a new env, `confirm`; the existing `ppg` env is not touched.
   ```
   cd C:\PPG\CONFIRM_C
   INSTALL_CONFIRM_ENV.bat
   ```
   The last line must print `ENV OK 2.14.1 0.22.1`.
4. **Self-test** on synthetic data, 10–20 min:
   ```
   conda activate confirm
   SELFTEST.bat
   ```
   It must end with `SELFTEST PASSED`.
5. **Main run.** It can be resumed: if it stops, run the same command again and finished parts are skipped.
   ```
   conda activate confirm
   RUN_CONFIRM.bat 1 5
   ```
   This runs:
   - steps 1–2: data preparation, which includes deriving the WESAD ECG heart rate;
   - step 3: our ResNet on WESAD, seed 42;
   - step 4: BeliefPPG on DaLiA, seed 42;
   - step 5: the interim analysis.

   Then bring back `C:\PPG\confirm\confirm_results.zip`.
6. **Remaining steps**, when step 5 is done:
   ```
   RUN_CONFIRM.bat 6 9
   ```
   This runs ResNet seeds 1 and 123 and BeliefPPG on WESAD. Bring back the new `confirm_results.zip`.

`RUN_CONFIRM.bat` looks for the DaLiA folder (`S1\S1.pkl`) in `C:\PPG\ppg\PPG_FieldStudy`, `C:\PPG\PPG_FieldStudy` and `C:\PPG\data\PPG_FieldStudy`. If yours is elsewhere, set `DALIA=` at the top.

## Expected time, CPU only

| Step | Content | Approximate time |
|---|---|---|
| 1–2 | Data preparation | 10–30 min |
| 3 | ResNet WESAD, 15 folds + 6 arms × 4 operators | 4–10 h |
| 4 | BeliefPPG DaLiA, 15 folds of up to 100 epochs + fine-tuning | 10–25 h |
| 6–7 | ResNet WESAD seeds 1 and 123 | 8–20 h |
| 8 | BeliefPPG WESAD | 8–15 h |

**Progress.** The console shows only the step names. Detailed progress goes to:
- `C:\PPG\confirm\confirm_run_log.txt`
- `C:\PPG\confirm\wesad\resnet_seed42\run_log.txt`
- `C:\PPG\confirm\dalia\belief_seed42\run_log.txt`

To watch a log live, open a second console and run `powershell Get-Content C:\PPG\confirm\dalia\belief_seed42\run_log.txt -Wait`.

**Running two steps in parallel.** With 16 or more CPU cores, steps 3 and 4 can run at the same time in two consoles:
```
RUN_CONFIRM.bat 3 3
RUN_CONFIRM.bat 4 4
```

## Rules

- Do not edit `PREREGISTRATION.md`, `confirm_common.py`, `prep_data.py`, `run_resnet.py`, `run_beliefppg.py` or `analyze.py`. If a change is unavoidable, for example because of an error, record it in `DEVIATIONS.md`; `freeze_check.py` logs the difference.
- Report every result as it comes, whatever the outcome.

## తెలుగులో సంక్షిప్తంగా

1. WESAD డౌన్‌లోడ్ చేసి `C:\PPG\data\WESAD` లో unzip చేయండి. `S2\S2.pkl` ఉండాలి.
2. ఈ ఫోల్డర్‌ని `C:\PPG\CONFIRM_C` కి కాపీ చేయండి.
3. `INSTALL_CONFIRM_ENV.bat` ఒక్కసారి రన్ చేయండి. చివరి లైన్‌లో `ENV OK` రావాలి.
4. `conda activate confirm` తర్వాత `SELFTEST.bat` రన్ చేయండి. `SELFTEST PASSED` రావాలి.
5. `RUN_CONFIRM.bat 1 5` రన్ చేయండి. పూర్తయ్యాక `C:\PPG\confirm\confirm_results.zip` పంపండి.
6. తర్వాత `RUN_CONFIRM.bat 6 9` రన్ చేసి మళ్లీ zip పంపండి.

మధ్యలో ఆగిపోతే అదే కమాండ్ మళ్లీ రన్ చేయండి. పూర్తైన భాగాలు skip అవుతాయి. ప్రోటోకాల్ ఫైల్స్‌ని మార్చవద్దు.
