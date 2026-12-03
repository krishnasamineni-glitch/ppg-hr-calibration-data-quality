@echo off
REM Upload this folder to https://github.com/krishnasamineni-glitch/ppg-hr-calibration-data-quality
REM 1. Create the empty repository on GitHub first (no README, no licence, no .gitignore).
REM 2. Double-click this file, or run it from a command prompt inside this folder.
REM 3. Sign in when Git asks.
cd /d "%~dp0"
git init
git branch -M main
git add .
git commit -m "Code, frozen protocols, configuration and subject-level results"
git remote remove origin 2>nul
git remote add origin https://github.com/krishnasamineni-glitch/ppg-hr-calibration-data-quality.git
git push -u origin main
pause
