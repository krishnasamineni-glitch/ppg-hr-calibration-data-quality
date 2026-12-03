"""Export Bland-Altman per-window data for BASE and AFP (float, C=300 s) from the LOSO folds."""
import os, glob, pandas as pd, numpy as np

import argparse
_ap = argparse.ArgumentParser()
_ap.add_argument("--results", default=r"D:\Veeraswamy\Paper-1\Paper-2\paper2 results v3 clean")
ROOT = _ap.parse_args().results
OUT  = os.path.join(ROOT, "origin_data")
os.makedirs(OUT, exist_ok=True)

WANT = [("BASE", "chrono", 0), ("BASE", "spread", 0), ("AFP", "spread", 300), ("AFP", "chrono", 300)]
rows = {k: [] for k in WANT}

for f in sorted(glob.glob(os.path.join(ROOT, "folds", "fold_S*", "predictions.csv"))):
    d = pd.read_csv(f, usecols=["subject","protocol","method","calib_sec","precision","y_true","y_pred"])
    d = d[d.precision == "float"]
    for key in WANT:
        m, p, c = key
        s = d[(d.method == m) & (d.protocol == p) & (d.calib_sec == c)]
        if len(s):
            rows[key].append(s[["subject","y_true","y_pred"]])
    print("read", os.path.basename(os.path.dirname(f)), flush=True)

for (m, p, c), parts in rows.items():
    if not parts:
        print("MISSING", m, p, c); continue
    d = pd.concat(parts, ignore_index=True)
    mean = (d.y_true + d.y_pred) / 2.0
    diff = d.y_pred - d.y_true
    bias, sd = diff.mean(), diff.std(ddof=1)
    lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
    mae = diff.abs().mean()
    out = pd.DataFrame({"subject": d.subject, "mean_bpm": mean, "diff_bpm": diff,
                        "bias": bias, "LoA_low": lo, "LoA_high": hi})
    name = f"F3_{p}_{m}.csv"
    out.to_csv(os.path.join(OUT, name), index=False)
    print(f"{name}: n={len(out)} bias={bias:+.3f} LoA=[{lo:.3f},{hi:.3f}] width={hi-lo:.3f} MAE={mae:.3f} "
          f"within5={100*(diff.abs()<5).mean():.1f}%", flush=True)
print("done")
