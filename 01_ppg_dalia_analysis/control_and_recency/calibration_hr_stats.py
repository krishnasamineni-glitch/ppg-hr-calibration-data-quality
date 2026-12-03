"""
calibration_hr_stats.py   (answers: Reviewer 1 comment 2, Reviewer 2 section 2 'histogram', Reviewer 3 comment 2)
=============================================================================================================
Heart-rate and activity distributions of the contiguous and distributed calibration sets and of the test region.
Needs only results/processed/S*.npz. No TensorFlow, a few seconds in total.

    python calibration_hr_stats.py --results <WORK_ROOT>\\seed42
Output (in <results>\\revision\\hrstats):
    per_subject_calibration_stats.csv   one row per subject and set (windows, segments, activities, HR mean/SD, gap)
    hr_hist.csv                         HR histogram (5 bpm bins) of contiguous, distributed, first-300s and test region
    activity_fraction.csv               activity share of each set
    hr_summary.txt                      pooled numbers for the text
"""
import os, sys, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C
import calib_sets as S


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True)
    a = ap.parse_args()
    C.OUTPUT_ROOT = os.path.abspath(a.results)
    from ppgp import data as D
    out = os.path.join(C.OUTPUT_ROOT, "revision", "hrstats"); os.makedirs(out, exist_ok=True)
    names = ("contiguous", "distributed", "test region")
    rows, pooled, actc = [], {k: [] for k in names}, {k: [] for k in names}
    for subj in C.SUBJECTS:
        X, y, act, t0 = D.load_subject_windows(subj)
        t1, total, cal_end, test = S.geometry(t0)
        sets = {"contiguous": S.contiguous_early(t0), "distributed": S.distributed_paper(t0), "test region": test}
        for name, idx in sets.items():
            info = S.describe(t0, y, act, idx) if name != "test region" else dict(
                n_windows=len(idx), hr_mean=float(y[idx].mean()), hr_sd=float(y[idx].std(ddof=1)),
                n_activities=len(set(int(v) for v in act[idx] if v >= 0)))
            rows.append(dict(subject=subj, set=name, **{k: v for k, v in info.items() if k != "activity_counts"}))
            pooled[name].append(y[idx]); actc[name].append(act[idx])
    pd.DataFrame(rows).to_csv(os.path.join(out, "per_subject_calibration_stats.csv"), index=False)
    bins = np.arange(30, 195, 5)
    h = {"bin_low": bins[:-1]}
    for name in pooled:
        v = np.concatenate(pooled[name]); h[name] = np.histogram(v, bins=bins)[0] / len(v)
    pd.DataFrame(h).to_csv(os.path.join(out, "hr_hist.csv"), index=False)
    ar = []
    for name in actc:
        v = np.concatenate(actc[name]); v = v[v >= 0]
        for k in sorted(C.ACTIVITY_NAMES):
            ar.append(dict(set=name, activity=C.ACTIVITY_NAMES[k], fraction=float((v == k).mean())))
    pd.DataFrame(ar).to_csv(os.path.join(out, "activity_fraction.csv"), index=False)
    r = pd.DataFrame(rows)
    lines = []
    for name in pooled:
        v = np.concatenate(pooled[name])
        lines.append(f"{name:12s} pooled HR mean {v.mean():6.1f} sd {v.std(ddof=1):5.1f} bpm; "
                     f"median per-subject activity labels {r[r.set==name].n_activities.median():.0f}")
    open(os.path.join(out, "hr_summary.txt"), "w").write("\n".join(lines) + "\n"); print("\n".join(lines))


if __name__ == "__main__":
    main()
