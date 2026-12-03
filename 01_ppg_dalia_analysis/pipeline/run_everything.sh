#!/bin/sh
# Linux:   conda activate ppg ; chmod +x run_everything.sh
#          nohup ./run_everything.sh > /dev/null 2>&1 &     <- survives logout
cd "$(dirname "$0")"
export TF_USE_LEGACY_KERAS=1 TF_CPP_MIN_LOG_LEVEL=2 TF_ENABLE_ONEDNN_OPTS=0
python run_all_stages.py --seeds 42 1 2 --primary-seed 42 --n-schedules 30
