# Study E - how to run (HPC, Windows)

1. Extract to C:\PPG\CONFIRM_E. Study C results must still be in C:\PPG\confirm (Study E reads its caches and models).
2. Recommended: commit PREREGISTRATION_E.md and FREEZE_MANIFEST_E.txt to the private GitHub repository (or OSF) before running.
3. Anaconda Prompt:  conda activate confirm  ->  cd /d C:\PPG\CONFIRM_E  ->  SELFTEST_E.bat  (expect SELFTEST PASSED)
4. RUN_E.bat   (about 20-24 h; resumable; do not open CSV files before step 9)
5. Bring back C:\PPG\confirm\E_results.zip
