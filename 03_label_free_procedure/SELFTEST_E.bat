@echo off
REM 10-20 minute self-test of Study E on SYNTHETIC data only (no real data is read).
setlocal
cd /d "%~dp0"
set "ST=%~dp0selftest_work"
if exist "%ST%" rmdir /s /q "%ST%"
python tools\make_synthetic.py "%ST%\data\WESAD" wesad 40 || goto :fail
python tools\make_synthetic.py "%ST%\data\DALIA" dalia 40 || goto :fail
python prep_data.py --dataset wesad --data-root "%ST%\data\WESAD" --work "%ST%" || goto :fail
python prep_data.py --dataset dalia --data-root "%ST%\data\DALIA" --work "%ST%" || goto :fail
python run_E.py --model resnet --dataset wesad --work "%ST%" --seed 42 --subjects S2 --epochs 1 || goto :fail
python run_E.py --model belief --dataset dalia --work "%ST%" --seed 42 --subjects S1 --max-epochs 1 || goto :fail
if not exist "%ST%\studyE\resnet_wesad_seed42\subjects\S2.csv" goto :fail
if not exist "%ST%\studyE\belief_dalia_seed42\subjects\S1.csv" goto :fail
python freeze_check_E.py "%ST%\selftest_log.txt"
echo.
echo SELFTEST PASSED. Now run RUN_E.bat
exit /b 0
:fail
echo SELFTEST FAILED - send a photo of the screen
exit /b 1
