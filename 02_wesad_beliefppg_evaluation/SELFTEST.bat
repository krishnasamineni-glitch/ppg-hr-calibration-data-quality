@echo off
REM 10 to 20 minute self-test on SYNTHETIC data: checks the environment and every step before the long run.
setlocal
cd /d "%~dp0"
set "ST=%~dp0selftest_work"
if exist "%ST%" rmdir /s /q "%ST%"
python tools\make_synthetic.py "%ST%\data\WESAD" wesad 24 || goto :fail
python tools\make_synthetic.py "%ST%\data\DALIA" dalia 24 || goto :fail
python prep_data.py --dataset wesad --data-root "%ST%\data\WESAD" --work "%ST%" || goto :fail
python prep_data.py --dataset dalia --data-root "%ST%\data\DALIA" --work "%ST%" || goto :fail
python run_resnet.py --dataset wesad --work "%ST%" --seed 42 --subjects S2 --epochs 1 || goto :fail
python run_beliefppg.py --dataset dalia --work "%ST%" --seed 42 --subjects S1 --max-epochs 1 || goto :fail
python freeze_check.py "%ST%\selftest_log.txt"
echo.
echo SELFTEST PASSED. Now run RUN_CONFIRM.bat
exit /b 0
:fail
echo SELFTEST FAILED - send the screen output
exit /b 1
