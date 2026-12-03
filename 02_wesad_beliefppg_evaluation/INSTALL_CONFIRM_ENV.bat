@echo off
REM Creates the conda environment "confirm" for confirmation study C (does not touch the existing "ppg" env).
call conda create -y -n confirm python=3.11
if errorlevel 1 (echo ERROR: conda create failed & exit /b 1)
call conda activate confirm
python -m pip install --upgrade pip
python -m pip install tensorflow==2.14.1 tensorflow-probability==0.22.1 numpy==1.26.4 scipy==1.11.4 pandas==2.1.4 scikit-learn neurokit2
python -c "import tensorflow as tf, tensorflow_probability as tfp, neurokit2, scipy, pandas; print('ENV OK', tf.__version__, tfp.__version__)"
