@echo off
REM ===================================================================
REM  RUN_EVERYTHING.bat  -  the whole study on this machine, unattended.
REM
REM  It runs, in order and without asking anything:
REM     check -> smoke -> complete study for seeds 42, 1, 2
REM           -> derived quantities -> schedule robustness
REM           -> seed comparison -> manuscript numbers
REM           -> LaTeX figure data -> paper pack -> results zip
REM
REM  Everything it runs is recorded:
REM     work\hpc_run_log.txt        every command and all output
REM     work\command_manifest.csv   stage, command, time, minutes, exit code
REM     work\paper_pack\            all numbers, tables and figure data
REM
REM  Start it, then walk away.  If it stops for any reason, run it again -
REM  finished folds and seeds are skipped.
REM
REM  Before you start:   conda activate ppg
REM ===================================================================
setlocal
cd /d "%~dp0"
set "TF_USE_LEGACY_KERAS=1"
set "TF_CPP_MIN_LOG_LEVEL=2"
set "TF_ENABLE_ONEDNN_OPTS=0"
python run_all_stages.py --seeds 42 1 2 --primary-seed 42 --n-schedules 30
echo.
echo ==================================================================
echo  Finished.  Carry back:  hpc_results.zip
echo  Everything for the paper is in:  work\paper_pack\
echo ==================================================================
pause
