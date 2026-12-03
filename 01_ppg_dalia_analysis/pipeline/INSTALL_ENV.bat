@echo off
REM ===================================================================
REM  INSTALL_ENV.bat  -  creates the conda environment for this study.
REM  Run it ONCE, from an Anaconda Prompt, inside C:\ppg\PPG_HPC.
REM  It takes 10-15 minutes and needs internet access.
REM ===================================================================
setlocal
cd /d "%~dp0"
echo Creating conda environment "ppg" with python 3.12 ...
call conda create -n ppg python=3.12.4 -y
if errorlevel 1 goto failed
echo.
echo Activating it ...
call conda activate ppg
if errorlevel 1 goto failed
echo.
echo Installing the pinned packages ...
python -m pip install --upgrade pip
python -m pip install -r requirements_hpc.txt
if errorlevel 1 goto failed
echo.
echo Checking what got installed ...
python print_env.py
echo.
echo ==================================================================
echo  Done.  From now on, every time you open a new Anaconda Prompt:
echo      conda activate ppg
echo      cd /d C:\ppg\PPG_HPC
echo ==================================================================
pause
goto end
:failed
echo.
echo Installation failed - send the lines above to Claude.
pause
:end
