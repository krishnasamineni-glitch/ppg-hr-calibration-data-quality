#!/bin/bash
WORK=${1:-/path/to/work}
python calibration_hr_stats.py --results $WORK/seed42
python control_calibration.py --results $WORK/seed42
python control_calibration.py --results $WORK/seed1 --config-seed 1000
python control_calibration.py --results $WORK/seed123 --config-seed 123000
python soa_sensitivity.py --results $WORK/seed42
python activity_subject_mae.py --results $WORK/seed42
python linear_baseline.py --results $WORK/seed42
python afp_diagnostics.py --results $WORK/seed42
for s in $(seq 1 15); do python tflite_diff_v2.py --subject S$s --results $WORK/seed42; done
