@echo off
REM =====================================================================================
REM  RUN_REVISION_CHEAP_v2.bat  -  Paper-2 (BMC Digital Health) revision runs, unattended.
REM  Uses the SAVED base models of seeds 42, 1 and 123.  No base model is retrained.
REM  Nothing existing is overwritten; every script writes into <seed>\revision\...
REM
REM  BEFORE (once):
REM    1. Copy ALL files of  REQUIRED_for_paper\8_rerun_scripts_for_reviewers\  (this file included) into
REM       C:\ppg\PPG_HPC\   (the folder that holds config.py, hpc_run.py and tflite_diff_v2.py).
REM       Do not replace config.py, hpc_paths.py or paths.json.
REM  RUN (Anaconda Prompt):
REM       cd /d C:\ppg\PPG_HPC
REM       conda activate ppg
REM       RUN_REVISION_CHEAP_v2.bat          (all steps)
REM       RUN_REVISION_CHEAP_v2.bat 8        (start again at step number 8; earlier steps are skipped)
REM  Total time: about 6 to 10 h (afp_diagnostics alone 3 to 6 h).  Log: revision_run_log.txt
REM  At the end, bring back:  C:\ppg\work\revision_results_all_seeds.zip  and  revision_run_log.txt
REM =====================================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"
set TF_USE_LEGACY_KERAS=1
set TF_ENABLE_ONEDNN_OPTS=0
set WORK=C:\ppg\work
set LOG=%~dp0revision_run_log.txt
set STEPNO=0
set START=1
if not "%~1"=="" set START=%~1
for %%F in (config.py calibration_hr_stats.py control_calibration.py calib_sets.py soa_sensitivity.py activity_subject_mae.py linear_baseline.py afp_diagnostics.py tflite_diff_v2.py) do (
  if not exist %%F (echo ERROR: %%F not found next to this file - see step 1 at the top & exit /b 1)
)
for %%S in (seed42 seed1 seed123) do if not exist %WORK%\%%S (echo ERROR: %WORK%\%%S not found - edit WORK at the top & exit /b 1)
python -c "import tensorflow, scipy, pandas; print('python OK', tensorflow.__version__)" || (echo ERROR: run "conda activate ppg" first & exit /b 1)

echo ==== revision runs start %date% %time% >> "%LOG%"
call :step "1 calibration HR and activity statistics"  calibration_hr_stats.py --results %WORK%\seed42
call :step "2a control calibration arms seed42"         control_calibration.py --results %WORK%\seed42
call :step "2b control calibration arms seed1"          control_calibration.py --results %WORK%\seed1 --config-seed 1000
call :step "2c control calibration arms seed123"        control_calibration.py --results %WORK%\seed123 --config-seed 123000
call :step "3 linear baseline"                          linear_baseline.py --results %WORK%\seed42
call :step "4 SOA shrinkage sensitivity"                soa_sensitivity.py --results %WORK%\seed42
call :step "5 per-subject activity MAE"                 activity_subject_mae.py --results %WORK%\seed42
call :step "6 AFP diagnostics - L2, clipped, epochs"    afp_diagnostics.py --results %WORK%\seed42
REM step 7: tflite_diff_v2.py always writes <seed>\tables\T11_tflite_payload.csv. The original file is backed up first,
REM each subject's output is moved into <seed>\revision\tflite\, and the original is put back at the end.
for %%D in (seed42 seed1 seed123) do call :tflite %%D
echo ==== revision runs end %date% %time% >> "%LOG%"

echo Collecting results ...
if exist %WORK%\revision_collect rmdir /s /q %WORK%\revision_collect
mkdir %WORK%\revision_collect
for %%D in (seed42 seed1 seed123) do if exist %WORK%\%%D\revision xcopy /e /i /q /y %WORK%\%%D\revision %WORK%\revision_collect\%%D\revision >nul
copy /y "%LOG%" %WORK%\revision_collect\ >nul
powershell -NoProfile -Command "Compress-Archive -Path '%WORK%\revision_collect\*' -DestinationPath '%WORK%\revision_results_all_seeds.zip' -Force"
echo.
type "%LOG%"
echo.
echo Bring back: %WORK%\revision_results_all_seeds.zip
endlocal & exit /b 0

:tflite
set SD=%WORK%\%1
if not exist %SD%\revision\tflite mkdir %SD%\revision\tflite
if exist %SD%\tables\T11_tflite_payload.csv copy /y %SD%\tables\T11_tflite_payload.csv %SD%\revision\tflite\T11_original_backup.csv >nul
for %%S in (S1 S2 S3 S4 S5 S6 S7 S8 S9 S10 S11 S12 S13 S14 S15) do (
  call :step "7 tflite tensor diff %1 %%S" tflite_diff_v2.py --subject %%S --results %SD%
  if exist %SD%\tables\T11_tflite_payload.csv move /y %SD%\tables\T11_tflite_payload.csv %SD%\revision\tflite\T11_tflite_payload_%%S.csv >nul
)
if exist %SD%\revision\tflite\T11_original_backup.csv copy /y %SD%\revision\tflite\T11_original_backup.csv %SD%\tables\T11_tflite_payload.csv >nul
exit /b 0

:step
set /a STEPNO+=1
set "NAME=%~1"
shift
set ARGS=
:collect
if "%~1"=="" goto runit
set ARGS=!ARGS! %1
shift
goto collect
:runit
if !STEPNO! LSS !START! (
  echo [!STEPNO!] skipped
  exit /b 0
)
echo ===== [!STEPNO!] !NAME! =====
echo ---- START [!STEPNO!] !NAME!  %date% %time% >> "%LOG%"
python !ARGS! >> "%LOG%" 2>&1
set RC=!errorlevel!
if !RC! NEQ 0 (
  echo ---- FAILED [!STEPNO!] !NAME! exit !RC! - continuing >> "%LOG%"
  echo      FAILED, see log
) else (
  echo ---- OK [!STEPNO!] !NAME!  %time% >> "%LOG%"
)
exit /b 0
