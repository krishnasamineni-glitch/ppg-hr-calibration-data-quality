@echo off
REM =====================================================================================
REM  RUN_RECENCY_ARMS.bat - experiment R: recency against heart-rate resemblance, 3 seeds, unattended.
REM  Uses the SAVED base models. Nothing existing is overwritten; writes into <seed>\revision\recency\.
REM  BEFORE (once): copy recency_vs_resemblance.py and THIS file into C:\ppg\PPG_HPC
REM                 (next to config.py and calib_sets.py; calib_sets.py came with the earlier revision runs).
REM  RUN (Anaconda Prompt):
REM       cd /d C:\ppg\PPG_HPC
REM       conda activate ppg
REM       RUN_RECENCY_ARMS.bat
REM  About 1 h. Log: recency_run_log.txt.  Bring back: C:\ppg\work\recency_results_all_seeds.zip
REM =====================================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"
set TF_USE_LEGACY_KERAS=1
set TF_ENABLE_ONEDNN_OPTS=0
set WORK=C:\ppg\work
set LOG=%~dp0recency_run_log.txt
for %%F in (config.py calib_sets.py recency_vs_resemblance.py) do (
  if not exist %%F (echo ERROR: %%F not found next to this file & exit /b 1)
)
for %%S in (seed42 seed1 seed123) do if not exist %WORK%\%%S (echo ERROR: %WORK%\%%S not found - edit WORK at the top & exit /b 1)
python -c "import tensorflow, scipy, pandas; print('python OK', tensorflow.__version__)" || (echo ERROR: run "conda activate ppg" first & exit /b 1)

echo ==== recency runs start %date% %time% >> "%LOG%"
call :step "R seed42"  recency_vs_resemblance.py --results %WORK%\seed42
call :step "R seed1"   recency_vs_resemblance.py --results %WORK%\seed1 --config-seed 1000
call :step "R seed123" recency_vs_resemblance.py --results %WORK%\seed123 --config-seed 123000
echo ==== recency runs end %date% %time% >> "%LOG%"

echo Collecting results ...
if exist %WORK%\recency_collect rmdir /s /q %WORK%\recency_collect
mkdir %WORK%\recency_collect
for %%D in (seed42 seed1 seed123) do if exist %WORK%\%%D\revision\recency xcopy /e /i /q /y %WORK%\%%D\revision\recency %WORK%\recency_collect\%%D\recency >nul
copy /y "%LOG%" %WORK%\recency_collect\ >nul
powershell -NoProfile -Command "Compress-Archive -Path '%WORK%\recency_collect\*' -DestinationPath '%WORK%\recency_results_all_seeds.zip' -Force"
echo.
type "%LOG%"
echo.
echo Bring back: %WORK%\recency_results_all_seeds.zip
endlocal & exit /b 0

:step
set "NAME=%~1"
shift
set ARGS=
:collect
if "%~1"=="" goto runit
set ARGS=!ARGS! %1
shift
goto collect
:runit
echo ===== !NAME! =====
echo ---- START !NAME!  %date% %time% >> "%LOG%"
python !ARGS! >> "%LOG%" 2>&1
set RC=!errorlevel!
if !RC! NEQ 0 (
  echo ---- FAILED !NAME! exit !RC! - continuing >> "%LOG%"
  echo      FAILED, see log
) else (
  echo ---- OK !NAME!  %time% >> "%LOG%"
)
exit /b 0
