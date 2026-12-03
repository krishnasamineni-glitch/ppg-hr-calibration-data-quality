"""
export_latex_data.py
====================
Turn a finished run's plot values into the .dat files that the LaTeX figure
package (Paper2_LaTeX_Figures) reads, so the figures can be rebuilt from the
new results without any manual step.

    python export_latex_data.py --results "C:\\ppg\\work\\seed42" --out "C:\\ppg\\work\\paper_pack\\latex_data"

Reads  <results>/origin_data/*.csv   (written by the report stage)
Writes <out>/F1_*.dat, F2_*.dat, F4_*.dat, F5_*.dat,
       F6_S*.dat + F6_mean.dat       (training curves split per fold)
       F3_*.dat + _thin4 + _thin10   (Bland-Altman, full and reduced)
Copy the contents of <out> over the package's data\\ folder and run build.bat.
"""
import os, glob, argparse
import numpy as np, pandas as pd


def write_dat(df, path, floatfmt="%.6f"):
    df.to_csv(path, sep=" ", index=False, float_format=floatfmt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    src = os.path.join(os.path.abspath(a.results), "origin_data")
    out = os.path.abspath(a.out)
    os.makedirs(out, exist_ok=True)
    if not os.path.isdir(src):
        print("no origin_data folder in", a.results); return
    n = 0

    for f in sorted(glob.glob(os.path.join(src, "*.csv"))):
        name = os.path.splitext(os.path.basename(f))[0]
        d = pd.read_csv(f)

        if name.startswith("F6"):                       # training curves
            for s, g in d.groupby(d.columns[0]):
                write_dat(g[["epoch", "train_mae", "val_mae"]], os.path.join(out, f"F6_{s}.dat"), "%.4f")
                n += 1
            m = d.groupby("epoch")[["train_mae", "val_mae"]].mean().reset_index()
            write_dat(m, os.path.join(out, "F6_mean.dat"), "%.4f"); n += 1

        elif name.startswith("F3"):                     # Bland-Altman, per window
            small = d[["mean_bpm", "diff_bpm"]].round(3)
            write_dat(small, os.path.join(out, name + ".dat"), "%.3f")
            write_dat(small.iloc[::4], os.path.join(out, name + "_thin4.dat"), "%.3f")
            write_dat(small.iloc[::10], os.path.join(out, name + "_thin10.dat"), "%.3f")
            n += 3
            bias = float(d["diff_bpm"].mean())
            lo, hi = float(d["LoA_low"].iloc[0]), float(d["LoA_high"].iloc[0])
            mae = float(d["diff_bpm"].abs().mean())
            w5 = float(100 * (d["diff_bpm"].abs() < 5).mean())
            with open(os.path.join(out, "F3_annotations.txt"), "a") as t:
                t.write(f"{name}: bias={bias:+.3f} LoA=[{lo:.3f},{hi:.3f}] width={hi-lo:.3f} "
                        f"MAE={mae:.3f} within5={w5:.1f}%\n")

        else:                                           # F1, F2, F4, F5 tables
            write_dat(d, os.path.join(out, name + ".dat")); n += 1

    print(f"{n} .dat files written to {out}")
    print("The numbers annotated in the Bland-Altman panels are in F3_annotations.txt")


if __name__ == "__main__":
    main()
