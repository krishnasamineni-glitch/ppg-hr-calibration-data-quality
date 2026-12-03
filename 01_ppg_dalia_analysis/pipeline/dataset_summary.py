"""Per-subject dataset and split summary for the Materials section of Paper-2."""
import os, glob, numpy as np, pandas as pd
import config as C
from ppgp.personalize import make_split

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--results", default=r"D:\Veeraswamy\Paper-1\Paper-2\paper2 results v3 clean")
ROOT = _ap.parse_args().results
OUT  = os.path.join(ROOT, "tables", "T_dataset_summary.csv")
ACT  = {0:"transient",1:"sitting",2:"stairs",3:"table soccer",4:"cycling",
        5:"driving",6:"lunch",7:"walking",8:"working"}

rows = []
for f in sorted(glob.glob(os.path.join(ROOT, "processed", "S*.npz")),
                key=lambda p: int(os.path.basename(p)[1:-4])):
    s = os.path.basename(f)[:-4]
    d = np.load(f)
    t0, y, act = d["t0"], d["y"], d["act"]
    dur = float(t0[-1] + C.WIN_SEC)
    cal_sp, test = make_split(t0, "spread", C.DEFAULT_CALIB_SEC, C.DEFAULT_CALIB_SEC)
    cal_ch, _    = make_split(t0, "chrono", C.DEFAULT_CALIB_SEC, C.DEFAULT_CALIB_SEC)
    acts_all  = sorted(set(int(a) for a in act))
    acts_test = sorted(set(int(a) for a in act[test]))
    rows.append(dict(
        subject=s,
        duration_min=round(dur/60.0, 1),
        windows=len(t0),
        calib_windows_spread=len(cal_sp),
        calib_windows_chrono=len(cal_ch),
        test_windows=len(test),
        hr_min=round(float(y.min()), 1),
        hr_mean=round(float(y.mean()), 1),
        hr_max=round(float(y.max()), 1),
        hr_sd=round(float(y.std(ddof=1)), 1),
        activities_recording=len(acts_all),
        activities_test=len(acts_test),
        activities_calib_spread=len(set(int(a) for a in act[cal_sp])),
        activities_calib_chrono=len(set(int(a) for a in act[cal_ch])),
        removed_by_hr_filter=0,
    ))
    print(rows[-1], flush=True)

df = pd.DataFrame(rows)
tot = dict(subject="All", duration_min=round(df.duration_min.sum(),1),
           windows=int(df.windows.sum()),
           calib_windows_spread=int(df.calib_windows_spread.sum()),
           calib_windows_chrono=int(df.calib_windows_chrono.sum()),
           test_windows=int(df.test_windows.sum()),
           hr_min=df.hr_min.min(), hr_mean=round(df.hr_mean.mean(),1), hr_max=df.hr_max.max(),
           hr_sd="", activities_recording="", activities_test="",
           activities_calib_spread="", activities_calib_chrono="", removed_by_hr_filter=0)
df = pd.concat([df, pd.DataFrame([tot])], ignore_index=True)
df.to_csv(OUT, index=False)
print("\nwritten", OUT)
print("median activities touched: spread",
      int(df.activities_calib_spread[:-1].median()), "range",
      (int(df.activities_calib_spread[:-1].min()), int(df.activities_calib_spread[:-1].max())),
      "| chrono", int(df.activities_calib_chrono[:-1].median()), "range",
      (int(df.activities_calib_chrono[:-1].min()), int(df.activities_calib_chrono[:-1].max())))
