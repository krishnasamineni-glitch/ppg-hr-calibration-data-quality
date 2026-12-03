#!/bin/sh
# Linux version of START_HERE.bat
#   bash start_here.sh                      (auto-detect the dataset)
#   bash start_here.sh --data /path/to/PPG_FieldStudy
#   nohup bash start_here.sh > start_here_console.txt 2>&1 &     <- survives logout
cd "$(dirname "$0")"
export TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=2 TF_ENABLE_ONEDNN_OPTS=0
set -e
echo "=========== 1/6 conda environment ==========="
conda env list | grep -q "^ppg " || conda create -n ppg python=3.12.4 -y
# shellcheck disable=SC1091
eval "$(conda shell.bash hook)"; conda activate ppg
echo "=========== 2/6 packages ==========="
python -m pip install --upgrade pip
python -m pip install -r requirements_hpc.txt   # for a GPU box: edit the first line to tensorflow[and-cuda]==2.17.0
python print_env.py
echo "=========== 3/6 dataset and paths ==========="
python setup_paths.py "$@"
echo "=========== 4/6 environment check ==========="
python hpc_run.py --stage check
echo "=========== 5/6 smoke test ==========="
python hpc_run.py --stage smoke || echo "(smoke needs base models; the full run trains them first)"
echo "=========== 6/6 the complete study ==========="
python run_all_stages.py --seeds 42 1 2 --primary-seed 42 --n-schedules 30
echo "Finished. Carry back hpc_results.zip; the paper material is in work/paper_pack/"
