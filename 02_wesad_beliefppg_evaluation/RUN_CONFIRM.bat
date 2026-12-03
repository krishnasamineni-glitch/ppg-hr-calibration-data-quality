@echo off
REM ============================================================================================================
REM Confirmation study C (pre-registered, see PREREGISTRATION.md).
REM   usage:  conda activate confirm
REM           RUN_CONFIRM.bat                  (all steps, resumable - finished folds/subjects are skipped)
REM           RUN_CONFIRM.bat 4                (start at step 4)
REM           RUN_CONFIRM.bat 1 5              (steps 1 to 5 only, then the interim zip)
REM Edit the three paths below if needed. WESAD: folder that contains S2\S2.pkl ... S17\S17.pkl.
REM DaLiA: folder that contains S1\S1.pkl ... S15\S15.pkl (PPG_FieldStudy).
REM ============================================================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "WORK=C:\PPG\confirm"
set "WESAD=C:\PPG\data\WESAD"
set "DALIA="
for %%P in ("C:\PPG\ppg\PPG_FieldStudy" "C:\PPG\PPG_FieldStudy" "C:\PPG\data\PPG_FieldStudy" "C:\PPG\ppg\data\PPG_FieldStudy" "D:\PPG_FieldStudy") do (
  if "!DALIA!"=="" if exist "%%~P\S1\S1.pkl" set "DALIA=%%~P"
)
set "START=%~1"
if "%START%"=="" set "START=1"
set "END=%~2"
if "%END%"=="" set "END=9"
if not exist "%WORK%" mkdir "%WORK%"
set "LOG=%WORK%\confirm_run_log.txt"
if not exist "%WESAD%\S2\S2.pkl" (echo ERROR: WESAD not found at %WESAD% - edit WESAD at the top & exit /b 1)
if "%DALIA%"=="" (echo ERROR: PPG-DaLiA not found - edit DALIA at the top & exit /b 1)
python -c "import tensorflow as tf, tensorflow_probability, neurokit2; print('python OK', tf.__version__)" || (echo ERROR: run "conda activate confirm" first & exit /b 1)
echo ==== confirmation run start %date% %time% WORK=%WORK% WESAD=%WESAD% DALIA=%DALIA% >> "%LOG%"
python freeze_check.py "%LOG%"

call :step 1 "prep WESAD"              prep_data.py --dataset wesad --data-root "%WESAD%" --work "%WORK%"
call :step 2 "prep DaLiA"              prep_data.py --dataset dalia --data-root "%DALIA%" --work "%WORK%"
call :step 3 "ResNet WESAD seed 42"    run_resnet.py --dataset wesad --work "%WORK%" --seed 42
call :step 4 "BeliefPPG DaLiA seed 42" run_beliefppg.py --dataset dalia --work "%WORK%" --seed 42
call :step 5 "interim analysis"        analyze.py --work "%WORK%"
call :step 6 "ResNet WESAD seed 1"     run_resnet.py --dataset wesad --work "%WORK%" --seed 1
call :step 7 "ResNet WESAD seed 123"   run_resnet.py --dataset wesad --work "%WORK%" --seed 123
call :step 8 "BeliefPPG WESAD seed 42" run_beliefppg.py --dataset wesad --work "%WORK%" --seed 42
call :step 9 "final analysis"          analyze.py --work "%WORK%"

echo Collecting results ...
set "OUT=%WORK%\confirm_collect"
if exist "%OUT%" rmdir /s /q "%OUT%"
mkdir "%OUT%"
copy /y "%WORK%\*.csv" "%OUT%\" >nul 2>&1
copy /y "%WORK%\*.md" "%OUT%\" >nul 2>&1
copy /y "%LOG%" "%OUT%\" >nul
for /d %%D in ("%WORK%\wesad" "%WORK%\dalia") do if exist "%%~D" robocopy "%%~D" "%OUT%\%%~nxD" *.csv *.txt *.json /S /XD cache belief_cache /NFL /NDL /NJH /NJS >nul
powershell -NoProfile -Command "Compress-Archive -Path '%OUT%\*' -DestinationPath '%WORK%\confirm_results.zip' -Force"
echo ==== confirmation run end %date% %time% >> "%LOG%"
echo.
echo Bring back: %WORK%\confirm_results.zip
exit /b 0

:step
set "N=%~1"
set "NAME=%~2"
if !N! LSS %START% (echo ---- SKIP !N! !NAME! & exit /b 0)
if !N! GTR %END% (echo ---- SKIP !N! !NAME! & exit /b 0)
shift & shift
echo.
echo ===== !N! !NAME! =====
echo ---- START !N! !NAME!  %date% %time% >> "%LOG%"
python %1 %2 %3 %4 %5 %6 %7 %8 %9 >> "%LOG%" 2>&1
if errorlevel 1 (echo ---- FAILED !N! !NAME! - see %LOG% >> "%LOG%" & echo FAILED !N! !NAME! - see %LOG%) else (echo ---- OK !N! !NAME!  %time% >> "%LOG%" & echo OK !N! !NAME!)
exit /b 0
