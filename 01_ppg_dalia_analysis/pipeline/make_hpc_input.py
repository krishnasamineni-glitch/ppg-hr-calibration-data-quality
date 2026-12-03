"""
make_hpc_input.py  -  run this on the PC that already has the finished study.

It packs only what the HPC experiments need (base models, normalization,
prepared windows, fold metadata) into one zip, leaving out the huge
predictions.csv files.

    python make_hpc_input.py --results "D:\\Veeraswamy\\Paper-1\\Paper-2\\paper2 results v3 clean"
"""
import os, argparse, zipfile

KEEP = ("base_model.keras", "norm.npz", "done.json", "history.json", "cost.csv")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    res = os.path.abspath(a.results)
    out = a.out or os.path.join(os.path.dirname(res), "hpc_input.zip")
    n = 0
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        proc = os.path.join(res, "processed")
        for f in sorted(os.listdir(proc)):
            if f.endswith(".npz"):
                z.write(os.path.join(proc, f), f"processed/{f}"); n += 1
        folds = os.path.join(res, "folds")
        for d in sorted(os.listdir(folds)):
            fd = os.path.join(folds, d)
            if not os.path.isdir(fd):
                continue
            for f in os.listdir(fd):
                if f in KEEP:
                    z.write(os.path.join(fd, f), f"folds/{d}/{f}"); n += 1
    print(f"{n} files -> {out}  ({os.path.getsize(out)/1e6:.0f} MB)")
    print("Copy this zip to the HPC and unzip it INSIDE the work folder.")


if __name__ == "__main__":
    main()
