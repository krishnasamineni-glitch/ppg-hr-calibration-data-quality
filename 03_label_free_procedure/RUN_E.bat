@echo off
REM ============================================================================================================
REM Study E: label-shift-aware personalization (pre-registered, see PREREGISTRATION_E.md).
REM Uses the caches and trained fold models of Study C in WORK. No raw data and no internet are needed.
REM   usage:  conda activate confirm
REM           RUN_E.bat           (all steps, resumable: finished subjects are skipped)
REM           RUN_E.bat 6         (start at step 6)
REM           RUN_E.bat 1 5       (steps 1 to 5 only)
REM Do NOT open the CSV files before step 9 has finished (blinding, PREREGISTRATION_E.md section 6).
REM ============================================================================================================
setlocal EnableDelayedExpansion
cd /d "%~dp0"
set "WORK=C:\PPG\confirm"
set "START=%~1"
if "%START%"=="" set "START=1"
set "END=%~2"
if "%END%"=="" set "END=9"
set "LOG=%WORK%\E_run_log.txt"
if not exist "%WORK%\wesad\cache\S2.npz" (echo ERROR: Study C WESAD cache not found in %WORK%\wesad\cache - check WORK at the top & exit /b 1)
if not exist "%WORK%\dalia\cache\S1.npz" (echo ERROR: Study C DaLiA cache not found in %WORK%\dalia\cache - check WORK at the top & exit /b 1)
python -c "import tensorflow as tf, tensorflow_probability; print('python OK', tf.__version__)" || (echo ERROR: run "conda activate confirm" first & exit /b 1)
echo ==== Study E run start %date% %time% WORK=%WORK% >> "%LOG%"
python freeze_check_E.py "%LOG%"

call :step 1 "ResNet WESAD seed 42"        run_E.py --model resnet --dataset wesad --work "%WORK%" --seed 42
call :step 2 "ResNet WESAD seed 1"         run_E.py --model resnet --dataset wesad --work "%WORK%" --seed 1
call :step 3 "ResNet WESAD seed 123"       run_E.py --model resnet --dataset wesad --work "%WORK%" --seed 123
call :step 4 "BeliefPPG DaLiA seed 42"     run_E.py --model belief --dataset dalia --work "%WORK%" --seed 42
call :step 5 "BeliefPPG WESAD seed 42"     run_E.py --model belief --dataset wesad --work "%WORK%" --seed 42
call :step 6 "ResNet DaLiA seed 42 (trains first)"  run_E.py --model resnet --dataset dalia --work "%WORK%" --seed 42
call :step 7 "ResNet DaLiA seed 1 (trains first)"   run_E.py --model resnet --dataset dalia --work "%WORK%" --seed 1
call :step 8 "ResNet DaLiA seed 123 (trains first)" run_E.py --model resnet --dataset dalia --work "%WORK%" --seed 123
call :step 9 "analysis"                    analyze_E.py --work "%WORK%"

if %END% LSS 9 (echo. & echo Steps %START%-%END% finished. Run RUN_E.bat 6 later to continue. & exit /b 0)
echo Collecting results ...
set "OUT=%WORK%\E_collect"
if exist "%OUT%" rmdir /s /q "%OUT%"
mkdir "%OUT%"
copy /y "%WORK%\E_*.csv" "%OUT%\" >nul 2>&1
copy /y "%WORK%\E_SUMMARY.md" "%OUT%\" >nul 2>&1
copy /y "%LOG%" "%OUT%\" >nul
robocopy "%WORK%\studyE" "%OUT%\studyE" *.csv *.txt /S /NFL /NDL /NJH /NJS >nul
for /d %%D in ("%WORK%\dalia\resnet_seed*") do robocopy "%%~D" "%OUT%\dalia_training\%%~nxD" done.json run_log.txt /S /NFL /NDL /NJH /NJS >nul
powershell -NoProfile -Command "Compress-Archive -Path '%OUT%\*' -DestinationPath '%WORK%\E_results.zip' -Force"
echo ==== Study E run end %date% %time% >> "%LOG%"
echo.
echo Bring back: %WORK%\E_results.zip
exit /b 0

:step
set "N=%~1"
set "NAME=%~2"
if !N! LSS %START% (echo ---- SKIP !N! !NAME! & exit /b 0)
if !N! GTR %END% (echo ---- SKIP !N! !NAME! & exit /b 0)
shift & shift
echo.
echo ===== !N! !NAME!  started %time% =====
echo ---- START !N! !NAME!  %date% %time% >> "%LOG%"
python %1 %2 %3 %4 %5 %6 %7 %8 %9 >> "%LOG%" 2>&1
if errorlevel 1 (echo ---- FAILED !N! !NAME! - see %LOG% >> "%LOG%" & echo FAILED !N! !NAME! - see %LOG%) else (echo ---- OK !N! !NAME!  %time% >> "%LOG%" & echo OK !N! !NAME!)
exit /b 0
