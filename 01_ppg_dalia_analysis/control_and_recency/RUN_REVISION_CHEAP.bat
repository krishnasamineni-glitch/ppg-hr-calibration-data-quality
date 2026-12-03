@echo off
REM Edit WORK to your WORK_ROOT (the folder that contains seed42, seed1, seed123)
set WORK=C:\ppg\work
python calibration_hr_stats.py --results %WORK%\seed42
python control_calibration.py --results %WORK%\seed42
python control_calibration.py --results %WORK%\seed1 --config-seed 1000
python control_calibration.py --results %WORK%\seed123 --config-seed 123000
python soa_sensitivity.py --results %WORK%\seed42
python activity_subject_mae.py --results %WORK%\seed42
python linear_baseline.py --results %WORK%\seed42
python afp_diagnostics.py --results %WORK%\seed42
for %%S in (S1 S2 S3 S4 S5 S6 S7 S8 S9 S10 S11 S12 S13 S14 S15) do python tflite_diff_v2.py --subject %%S --results %WORK%\seed42
