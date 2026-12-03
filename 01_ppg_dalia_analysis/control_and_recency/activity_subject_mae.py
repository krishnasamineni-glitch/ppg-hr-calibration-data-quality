"""
activity_subject_mae.py   (answers: Reviewer 3 section 4.4)
===========================================================
Per-subject activity MAE with subject-cluster bootstrap intervals, from the per-window predictions of the main
study (results/folds/fold_Sx/predictions.csv). Needs pandas and numpy only.

    python activity_subject_mae.py --results <WORK_ROOT>\\seed42
Output (in <results>\\revision\\activity): activity_subject_mae.csv, activity_summary.csv, activity_summary.txt
Activities with fewer than 5 contributing subjects are flagged 'low_n'.
"""
import os, sys, argparse
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config as C


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--results", required=True)
    ap.add_argument("--calib", type=int, default=300); ap.add_argument("--boot", type=int, default=10000)
    a = ap.parse_args()
    root = os.path.abspath(a.results)
    d = pd.concat([pd.read_csv(os.path.join(root, "folds", f"fold_{s}", "predictions.csv")) for s in C.SUBJECTS])
    d = d[d.precision == "float"]
    d = d[((d.method == "BASE")) | ((d.method == "AFP") & (d.calib_sec == a.calib))]
    d["ae"] = (d.y_pred - d.y_true).abs()
    d["arm"] = np.where(d.method == "BASE", "BASE", np.where(d.protocol == "chrono", "AFP contiguous", "AFP distributed"))
    d = pd.concat([d[d.arm != "BASE"], d[(d.arm == "BASE") & (d.protocol == "chrono")]])
    g = d.groupby(["arm", "activity", "subject"]).agg(mae=("ae", "mean"), n=("ae", "size")).reset_index()
    outdir = os.path.join(root, "revision", "activity"); os.makedirs(outdir, exist_ok=True)
    g["activity_name"] = g.activity.map(C.ACTIVITY_NAMES)
    g.to_csv(os.path.join(outdir, "activity_subject_mae.csv"), index=False)
    rng = np.random.default_rng(0); rows = []
    for (arm, act), q in g.groupby(["arm", "activity"]):
        v = q.mae.values
        boot = [rng.choice(v, len(v)).mean() for _ in range(a.boot)] if len(v) > 1 else [np.nan]
        lo, hi = np.nanpercentile(boot, [2.5, 97.5])
        rows.append(dict(arm=arm, activity=C.ACTIVITY_NAMES.get(act, act), n_subjects=len(v), n_windows=int(q.n.sum()),
                         mean_subject_mae=v.mean(), ci_low=lo, ci_high=hi, low_n=len(v) < 5))
    r = pd.DataFrame(rows); r.to_csv(os.path.join(outdir, "activity_summary.csv"), index=False)
    txt = r.round(2).to_string(index=False); open(os.path.join(outdir, "activity_summary.txt"), "w").write(txt + "\n"); print(txt)


if __name__ == "__main__":
    main()
