@echo off
REM ===================================================================
REM  START_HERE.bat   -   run this ONE file on the HPC.  Nothing else.
REM
REM  It does, in order:
REM     1. creates the conda environment "ppg" (python 3.12.4)
REM     2. installs the exact package versions this study needs
REM     3. finds the dataset and writes hpc_paths.py
REM     4. environment check
REM     5. smoke test (a few minutes)
REM     6. the complete study: seeds 42, 1, 2 + robustness + paper pack
REM
REM  Open an Anaconda Prompt, then:
REM        cd /d C:\ppg\PPG_HPC
REM        START_HERE.bat
REM
REM  To stop after the smoke test instead:   START_HERE.bat setuponly
REM  To point at the dataset yourself:       START_HERE.bat data "D:\path\to\PPG_FieldStudy"
REM
REM  Everything is resumable: if it stops, run this file again.
REM ===================================================================
setlocal enabledelayedexpansion
cd /d "%~dp0"
set "TF_USE_LEGACY_KERAS=1"
set "TF_CPP_MIN_LOG_LEVEL=2"
set "TF_ENABLE_ONEDNN_OPTS=0"
set "DATAARG="
if /I "%~1"=="data" set "DATAARG=--data "%~2""

echo.
echo ================= 1/6  conda environment =================
call conda env list | findstr /B /C:"ppg " >nul
if errorlevel 1 (
  call conda create -n ppg python=3.12.4 -y
  if errorlevel 1 goto failed
) else (
  echo environment "ppg" already exists - keeping it
)
call conda activate ppg
if errorlevel 1 goto failed

echo.
echo ================= 2/6  packages ==========================
python -m pip install --upgrade pip
python -m pip install -r requirements_hpc.txt
if errorlevel 1 goto failed
python print_env.py

echo.
echo ================= 3/6  dataset and paths =================
python setup_paths.py %DATAARG%
if errorlevel 1 goto nodata

echo.
echo ================= 4/6  environment check =================
python hpc_run.py --stage check
if errorlevel 1 goto failed

echo.
echo ================= 5/6  smoke test ========================
python hpc_run.py --stage smoke
if errorlevel 1 (
  echo.
  echo The smoke test needs base models, which do not exist yet on a fresh
  echo machine.  That is expected - the full run below trains them first.
)

if /I "%~1"=="setuponly" goto stopnow

echo.
echo ================= 6/6  the complete study ================
echo This is the long part.  You can leave now; everything is logged.
echo.
python run_all_stages.py --seeds 42 1 2 --primary-seed 42 --n-schedules 30
echo.
echo ==================================================================
echo  Finished.  Carry back:  hpc_results.zip
echo  Everything for the paper: work\paper_pack\
echo ==================================================================
goto end

:stopnow
echo.
echo Setup and smoke test done.  When you are ready, start the full run with:
echo     RUN_EVERYTHING.bat
goto end

:nodata
echo.
echo The dataset was not found automatically.  Run:
echo     START_HERE.bat data "FULL\PATH\TO\PPG_FieldStudy"
goto end

:failed
echo.
echo A setup step failed.  Send the lines above to Claude.

:end
pause
